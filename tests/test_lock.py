"""The lock that keeps a second writer off a directory, from Python.

`<path>.zdblock` beside the directory. A journaled index holds it for its
life, a save for the save, and a load while it reads where the file can be
locked. A second process is refused with a RuntimeError, CollectionLocked,
and a process killed holding the lock releases it with its exit. A child
forked, while no call on the index runs, from the process that opened a
journal refuses every mutation with JournalForked, and closes its copy of
the lock file just after the fork, so the lock stays with the parent.
A journaled directory this process cannot write opens read only, with a
RuntimeWarning, where the load replays its journal.
"""

import contextlib
import gc
import json
import os
import signal
import stat
import subprocess
import sys
import time

import numpy as np
import pytest
from zeusdb_vector_database import VectorDatabase

DIM = 8

# A process that journals the directory named first, adds one record, says
# it is ready in the file named second, and waits for the file named third.
HOLDER = """
import sys, time
import numpy as np
from zeusdb_vector_database import VectorDatabase
path, ready, go = sys.argv[1:4]
index = VectorDatabase().create("hnsw", dim=8, expected_size=10)
index.journal_to(path)
index.add({"ids": ["theirs"], "embeddings": np.full((1, 8), 0.5, dtype=np.float32)})
open(ready, "w").write("ready")
start = time.time()
import os
while not os.path.exists(go) and time.time() - start < 120:
    time.sleep(0.01)
"""


def build(n):
    rng = np.random.default_rng(n)
    index = VectorDatabase().create("hnsw", dim=DIM, expected_size=50)
    if n:
        result = index.add({"ids": [f"r{i}" for i in range(n)],
                            "embeddings": rng.standard_normal((n, DIM)).astype(np.float32)})
        assert result.is_success(), result.errors
    return index


def holder(tmp_path, name):
    path = tmp_path / name
    ready = tmp_path / f"{name}.ready"
    go = tmp_path / f"{name}.go"
    child = subprocess.Popen([sys.executable, "-c", HOLDER, str(path), str(ready), str(go)])
    start = time.time()
    while not ready.exists():
        assert child.poll() is None, "the holder exited before it was ready"
        assert time.time() - start < 60, "the holder never became ready"
        time.sleep(0.01)
    return child, path, go


def test_another_process_holding_the_journal_refuses_a_load_and_a_save(tmp_path):
    child, path, go = holder(tmp_path, "theirs.zdb")
    try:
        with pytest.raises(RuntimeError, match="is held by"):
            VectorDatabase().load(str(path))
        with pytest.raises(RuntimeError, match="A journal sits beside"):
            build(1).save(str(path))
    finally:
        go.write_text("")
        assert child.wait(timeout=60) == 0
    index = VectorDatabase().load(str(path))
    assert "theirs" in index


def test_a_killed_holder_releases_the_lock(tmp_path):
    """The system releases a killed holder's lock with its process. Windows
    may release it a moment after the process has exited, so the load is
    tried again for a bounded time."""
    child, path, _ = holder(tmp_path, "killed.zdb")
    child.kill()
    child.wait(timeout=60)
    deadline = time.time() + 10
    while True:
        try:
            index = VectorDatabase().load(str(path))
            break
        except RuntimeError as error:
            if "is held by" not in str(error) or time.time() > deadline:
                raise
            time.sleep(0.01)
    assert "theirs" in index, "the record the holder added survived the kill"


def test_a_journaled_directory_this_process_cannot_write_opens_read_only(tmp_path):
    """The lock file made read only stands for a medium that refuses writes:
    the load cannot open it for writing, so it replays the journal in memory,
    warns, and refuses every change. A save into another directory copies
    it, and the copy opens writable."""
    index = build(3)
    path = tmp_path / "ro.zdb"
    index.journal_to(str(path))
    result = index.add({"ids": ["late"], "embeddings": np.full((1, DIM), 0.25, dtype=np.float32)})
    assert result.is_success(), result.errors
    del index
    gc.collect()
    lock = tmp_path / "ro.zdb.zdblock"
    os.chmod(lock, stat.S_IREAD)
    try:
        if os.access(lock, os.W_OK):
            pytest.skip("this process writes through a read-only permission")
        with pytest.warns(RuntimeWarning, match="opened read only"):
            loaded = VectorDatabase().load(str(path))
        assert len(loaded) == 4 and "late" in loaded
        assert loaded.journal_path is None
        assert not any(key.startswith("journal_") for key in loaded.get_stats())
        refused = loaded.add({"ids": ["new"], "embeddings": np.zeros((1, DIM), dtype=np.float32)})
        assert refused.total_errors == 1 and "cannot write" in refused.errors[0], refused.errors
        for change in (lambda: loaded.remove_point("r0"),
                       lambda: loaded.checkpoint(),
                       lambda: loaded.journal_to(str(tmp_path / "elsewhere.zdb")),
                       lambda: loaded.save(str(path))):
            with pytest.raises(RuntimeError, match="cannot write"):
                change()
        copy = tmp_path / "copy.zdb"
        loaded.save(str(copy))
        assert "journal" not in json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
        del loaded
        gc.collect()
        writable = VectorDatabase().load(str(copy))
        assert len(writable) == 4
        assert writable.add({"ids": ["new"], "embeddings": np.zeros((1, DIM), dtype=np.float32)}).is_success()
    finally:
        os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
def test_a_forked_child_refuses_every_mutation_and_leaves_the_parent_whole(tmp_path):
    """The child shares the parent's open journal, so every mutation there is
    refused, and dropping the index there neither unlocks the directory nor
    stops the parent journaling."""
    index = build(2)
    path = tmp_path / "forked.zdb"
    index.journal_to(str(path))
    said = tmp_path / "child.said"
    pid = os.fork()
    if pid == 0:
        try:
            words = []
            result = index.add({"ids": ["child"], "embeddings": np.zeros((1, DIM), dtype=np.float32)})
            words.append("add refused" if result.total_errors == 1 and "forked" in result.errors[0]
                         else f"add {result.errors}")
            for name, change in (("remove", lambda: index.remove_point("r0")),
                                 ("checkpoint", lambda: index.checkpoint())):
                try:
                    change()
                    words.append(f"{name} ran")
                except RuntimeError as error:
                    words.append(f"{name} refused" if "forked" in str(error) else f"{name} {error}")
            del index
            gc.collect()
            said.write_text(", ".join(words))
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert said.read_text() == "add refused, remove refused, checkpoint refused"
    result = index.add({"ids": ["parent"], "embeddings": np.full((1, DIM), 0.5, dtype=np.float32)})
    assert result.is_success(), result.errors
    with pytest.raises(RuntimeError, match="is held by"):
        VectorDatabase().load(str(path))
    del index
    gc.collect()
    reopened = VectorDatabase().load(str(path))
    assert "parent" in reopened and "child" not in reopened and "r0" in reopened


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
def test_a_forked_child_creates_nothing_where_its_backup_is_refused(tmp_path):
    """A child forked from the process that journals an index refuses a
    backup into another directory before it takes the target's lock, so
    neither the folders the target would sit in nor the lock file beside it
    are created."""
    index = build(2)
    path = tmp_path / "forked.zdb"
    index.journal_to(str(path))
    said = tmp_path / "child.said"
    target = tmp_path / "new" / "deeper" / "copy.zdb"
    pid = os.fork()
    if pid == 0:
        try:
            try:
                index.backup(str(target))
                words = "backup ran"
            except RuntimeError as error:
                words = "backup refused" if "forked" in str(error) else f"backup {error}"
            made = "made" if (tmp_path / "new").exists() else "absent"
            said.write_text(f"{words}, target folder {made}")
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert said.read_text() == "backup refused, target folder absent"


# A process that journals the directory named first, adds one record and
# forks. The child writes its process id to the file named second and lives
# until the file named fourth exists, then writes the file named fifth and
# ends. The parent waits for the child's word, drops its index, loads the
# directory again, writes what the load said to the file named third, and
# ends while the child lives on.
FORKING_PARENT = """
import gc, os, sys, time
import numpy as np
from zeusdb_vector_database import VectorDatabase
path, child_said, parent_said, go, gone = sys.argv[1:6]

def say(name, words):
    with open(name + ".part", "w") as handle:
        handle.write(words)
    os.replace(name + ".part", name)

index = VectorDatabase().create("hnsw", dim=8, expected_size=10)
index.journal_to(path)
index.add({"ids": ["parent"], "embeddings": np.full((1, 8), 0.5, dtype=np.float32)})
pid = os.fork()
if pid == 0:
    try:
        say(child_said, str(os.getpid()))
        start = time.time()
        while not os.path.exists(go) and time.time() - start < 120:
            time.sleep(0.01)
        say(gone, "gone")
    finally:
        os._exit(0)
start = time.time()
while not os.path.exists(child_said) and time.time() - start < 60:
    time.sleep(0.01)
del index
gc.collect()
try:
    reopened = VectorDatabase().load(path)
    words = f"reopened {len(reopened)}"
    del reopened
    gc.collect()
except RuntimeError as error:
    words = f"refused: {error}"
say(parent_said, words)
"""

# A new process that loads the directory named first and prints what it holds.
LOADER = """
import sys
from zeusdb_vector_database import VectorDatabase
try:
    print(f"opened {len(VectorDatabase().load(sys.argv[1]))}")
except RuntimeError as error:
    print(f"refused: {error}")
"""


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
def test_a_forked_child_that_lives_on_holds_no_lock(tmp_path):
    """A child forked while an index is journaled closes its copy of the lock
    file just after the fork. While it lives, the parent drops its index and
    loads the directory again, and once the parent has ended a new process
    loads it as well."""
    path = tmp_path / "lives-on.zdb"
    child_said = tmp_path / "child.said"
    parent_said = tmp_path / "parent.said"
    go = tmp_path / "go"
    gone = tmp_path / "gone"
    parent = subprocess.Popen([sys.executable, "-c", FORKING_PARENT, str(path), str(child_said),
                               str(parent_said), str(go), str(gone)])
    child = None
    try:
        assert parent.wait(timeout=60) == 0
        child = int(child_said.read_text())
        assert parent_said.read_text() == "reopened 1"
        assert alive(child), "the child lives on after the parent has ended"
        loaded = subprocess.run([sys.executable, "-c", LOADER, str(path)],
                                capture_output=True, text=True, timeout=60)
        assert loaded.returncode == 0, loaded.stderr
        assert loaded.stdout.strip() == "opened 1"
        assert alive(child), "the child still lived while the new process loaded the directory"
    finally:
        go.write_text("")
        if child is not None:
            deadline = time.time() + 60
            while not gone.exists() and time.time() < deadline:
                time.sleep(0.01)
            if not gone.exists() and alive(child):
                os.kill(child, signal.SIGKILL)


# A program whose own hook before a fork runs once the lock files are held for
# the fork, since it is registered before the import. In the hook, the thread
# that forks lets another thread run, which drops an index that is journaled or
# forks as well. The alarm ends a program that waits for good.
FORK_BESIDE_A_THREAD = """
import os, signal, sys, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
way, path = sys.argv[1:3]
forking, dropped = threading.Event(), threading.Event()

def before():
    if not forking.is_set():
        forking.set()
        if way == "drop":
            dropped.wait()
        else:
            time.sleep(0.5)

os.register_at_fork(before=before)
from zeusdb_vector_database import VectorDatabase
signal.alarm(60)
held = [VectorDatabase().create("hnsw", dim=8)]
held[0].journal_to(path)

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0

def beside():
    forking.wait()
    if way == "drop":
        held.clear()
        dropped.set()
    else:
        fork()

thread = threading.Thread(target=beside)
thread.start()
fork()
thread.join()
held.clear()
print("opened", len(VectorDatabase().load(path)))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("way", ["drop", "fork"])
def test_a_thread_drops_an_index_or_forks_while_another_one_forks(tmp_path, way):
    """A thread that drops a journaled index, or that forks, while another
    thread is in the hooks before its own fork, waits for that thread with the
    interpreter released or not at all, so both go on. The lock goes with the
    index."""
    done = subprocess.run([sys.executable, "-c", FORK_BESIDE_A_THREAD, way,
                           str(tmp_path / "beside.zdb")],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "opened 0", done.stderr[-2000:]


# ------------------------------------------------------------
# A save whose lock file this process cannot write
# ------------------------------------------------------------
@contextlib.contextmanager
def read_only_lock(lock):
    """`lock` made read only, and made writable again after."""
    if not lock.exists():
        lock.write_bytes(b"")
    os.chmod(lock, stat.S_IREAD)
    try:
        if os.access(lock, os.W_OK):
            pytest.skip("this process writes through a read-only permission")
        yield
    finally:
        os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)


@contextlib.contextmanager
def held_shared(lock):
    """Another holder of `lock`, holding it shared through the system's own
    call: LockFileEx over every byte on Windows, and flock on Linux and
    macOS, which are the calls the engine's lock makes."""
    handle = open(lock, "rb")
    try:
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            class OVERLAPPED(ctypes.Structure):
                _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                            ("hEvent", wintypes.HANDLE)]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                            wintypes.DWORD, wintypes.DWORD,
                                            ctypes.POINTER(OVERLAPPED)]
            kernel32.LockFileEx.restype = wintypes.BOOL
            fail_immediately = 0x1
            assert kernel32.LockFileEx(msvcrt.get_osfhandle(handle.fileno()), fail_immediately,
                                       0, 0xFFFFFFFF, 0xFFFFFFFF,
                                       ctypes.byref(OVERLAPPED())), ctypes.get_last_error()
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield
    finally:
        handle.close()


# What every refusal of a save into a directory whose lock file this process
# cannot write ends with, after the system's own words.
UNWRITABLE_LOCK = (". A save or a backup writes a directory only while it holds this lock "
                   "exclusive, so nothing was written. Make the lock file writable, or save "
                   "into another directory.")


def test_a_save_or_backup_whose_lock_file_this_process_cannot_write_writes_nothing(tmp_path):
    """A lock file this process cannot open to write refuses a save and a
    backup into its directory, as it refuses a journal and makes a replaying
    load open read only, so no save writes the directory without holding the
    lock exclusive."""
    path = tmp_path / "unwritable.zdb"
    lock = tmp_path / "unwritable.zdb.zdblock"
    with read_only_lock(lock):
        index = build(3)
        for write in (index.save, index.backup):
            with pytest.raises(RuntimeError) as refusal:
                write(str(path))
            words = str(refusal.value)
            assert words.startswith(f"The lock file {lock} cannot be opened to write: "), words
            assert words.endswith(UNWRITABLE_LOCK), words
    assert not path.exists()


def test_a_save_writes_nothing_while_another_holder_holds_the_lock(tmp_path):
    """A save writes nothing while another holder holds the directory's lock
    shared, where this process cannot write the lock file. The other holder
    stands for a second such save, which would hold the lock shared beside the
    first."""
    path = tmp_path / "held.zdb"
    lock = tmp_path / "held.zdb.zdblock"
    with read_only_lock(lock), held_shared(lock):
        with pytest.raises(RuntimeError):
            build(3).save(str(path))
    assert not path.exists()
