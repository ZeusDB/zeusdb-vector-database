"""The interpreter rule every call on an index keeps.

A call that does more than a constant amount of work, or that may wait for a
writer, runs that part with the interpreter released, so other Python threads
run while it works or waits. A read of a guard or two keeps the interpreter
while every guard it takes is free, and releases it only to wait where a
writer holds one. A call of constant work keeps it throughout.

Each check stops a thread at a named point with `_engine._Pause` and has
another Python thread release it there. Every method of a Python class runs
with the interpreter held, so a release that finds the stopped thread waiting
shows that the call it stopped did not hold the interpreter at that point.
Where the call holds it, the releasing thread cannot run until the pause gives
up at its limit, and the release then finds no thread waiting. The last
checks make a log record or a span with a private function of `_engine`, in a
program of their own. Every wait in this module ends at a pause's limit, at a
join's, at a forked child's alarm or at the limit of such a program, so no
check hangs the suite.

`_Pause` and those functions exist only in an extension built with the
binding's `test-support` feature,

    maturin develop --release --features test-support

and on any other build every check here fails with words that say so.
"""

import json
import os
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import OWN_PIPE
from zeusdb_vector_database import VectorDatabase, _engine

Pause = getattr(_engine, "_Pause", None)

MISSING = (
    "zeusdb_vector_database._engine has no _Pause, so this extension was built "
    "without the binding's test-support feature. Build it with "
    "`maturin develop --release --features test-support` to run these checks."
)

# The longest a pause holds its thread and the longest a wait for one lasts,
# in seconds. It bounds how long a check takes on a build that holds the
# interpreter where the rule says to release it.
LIMIT = 30.0
# The longest a check waits for one of its threads to end, in seconds. Each
# thread's own waits end at a pause's limit, and no thread waits on more than
# two pauses.
JOIN_LIMIT = 3 * LIMIT

DIM = 8
RECORDS = 200
TOP_K = 10
TRAINING_SIZE = 1000
PQ = {"type": "pq", "subvectors": 4, "bits": 4, "training_size": TRAINING_SIZE}
NEW_ID = "written"


def new_pause(limit=LIMIT):
    """A `_Pause` with `limit`, or a failure naming the feature where the
    extension has no `_Pause`."""
    if Pause is None:
        pytest.fail(MISSING, pytrace=False)
    return Pause(limit)


@pytest.fixture(autouse=True)
def disarmed():
    """The main thread is armed nowhere once a check ends, whatever it
    armed."""
    yield
    if Pause is not None:
        Pause.disarm()


class Worker:
    """A thread that runs `work` once and keeps its result or its exception.

    `finish` waits for it within `JOIN_LIMIT` and raises nothing, for a
    `finally` block. `result` then fails where the thread is still running
    and raises what `work` raised, so a failure on the thread fails the check.
    """

    def __init__(self, work):
        self._work = work
        self._result = None
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self._result = self._work()
        except BaseException as exc:  # noqa: BLE001 - raised again by result()
            self._error = exc

    def start(self):
        self._thread.start()
        return self

    def finish(self):
        self._thread.join(timeout=JOIN_LIMIT)

    def result(self):
        assert not self._thread.is_alive(), (
            f"a thread of the check was still running after {JOIN_LIMIT} seconds"
        )
        if self._error is not None:
            raise self._error
        return self._result


def records(prefix, n, seed):
    """`n` records with ids `prefix0` upwards, the same vectors for the same
    seed, and an integer `kind` in their metadata."""
    vectors = np.random.default_rng(seed).random((n, DIM), dtype=np.float32)
    return {
        "ids": [f"{prefix}{i}" for i in range(n)],
        "vectors": vectors,
        "metadatas": [{"kind": i % 5} for i in range(n)],
    }


def plain_index():
    """An index of `RECORDS` records with `kind` declared as an indexed field
    and one index-level key."""
    index = VectorDatabase().create(
        "hnsw", dim=DIM, expected_size=4000, m=8, ef_construction=40,
        indexed_fields=["kind"],
    )
    result = index.add(records("r", RECORDS, seed=1))
    assert result.total_inserted == RECORDS, result.errors
    index.add_metadata({"owner": "checks"})
    return index


def quantized_index(collected):
    """A product-quantized index holding `collected` records, with `kind`
    declared as an indexed field and one index-level key. It is trained and
    quantized where `collected` reaches `TRAINING_SIZE`."""
    index = VectorDatabase().create(
        "hnsw", dim=DIM, expected_size=4000, m=8, ef_construction=40,
        indexed_fields=["kind"], quantization_config=PQ,
    )
    result = index.add(records("q", collected, seed=2))
    assert result.total_inserted == collected, result.errors
    index.add_metadata({"owner": "checks"})
    return index


def release_once_reached(pause):
    """Wait for `pause` to be reached, release it, and give the name of what
    reached it and whether the release found a thread waiting."""
    reached = pause.wait_reached()
    return reached, pause.release()


# ------------------------------------------------------------
# A call releases the interpreter for its work
# ------------------------------------------------------------


def test_get_stats_walks_with_the_interpreter_released():
    """`get_stats()` walks the index in the released part of its call. The
    main thread stops there, and a second Python thread runs and releases it
    while it waits, then the call returns its report."""
    pause = new_pause()
    index = plain_index()
    releaser = Worker(lambda: release_once_reached(pause)).start()
    try:
        pause.arm_next_call()
        stats = index.get_stats()
    finally:
        Pause.disarm()
        pause.release()
        releaser.finish()
    reached, released = releaser.result()
    assert reached == "get_stats()", (
        f"get_stats() never reached the released part of its call, and the "
        f"pause saw {reached!r}"
    )
    assert released, (
        "get_stats() held the interpreter at its pause, so no other Python "
        f"thread ran before the pause gave up after {LIMIT} seconds"
    )
    assert stats["total_vectors"] == str(RECORDS)


def stop_an_add(index, batch, point):
    """Add `batch` on a second thread stopped at `point`, search the index
    from this thread while it waits there, and release it.

    Gives what reached the pause, whether the release found the add waiting,
    the search's page, and the add's result.
    """
    pause = new_pause()

    def add():
        pause.arm_at(point)
        try:
            return index.add(batch)
        finally:
            Pause.disarm()

    adder = Worker(add).start()
    page = None
    released = False
    try:
        reached = pause.wait_reached()
        if reached is not None:
            page = index.search(batch["vectors"][0], top_k=TOP_K)
        released = pause.release()
    finally:
        pause.release()
        adder.finish()
    return reached, released, page, adder.result()


def test_add_inserts_with_the_interpreter_released():
    """`add()` inserts with the interpreter released. Stopped after its commit
    and before its installs, it lets this thread search the index and release
    it, the page holds none of the batch, and the add then inserts the whole
    batch."""
    index = plain_index()
    batch = records("b", 50, seed=3)
    reached, released, page, result = stop_an_add(index, batch, "add:before_installs")
    assert reached == "add:before_installs", (
        f"add() never reached add:before_installs, and the pause saw {reached!r}"
    )
    assert released, (
        "add() held the interpreter at its pause, so no other Python thread "
        f"ran before the pause gave up after {LIMIT} seconds"
    )
    assert 0 < len(page) <= TOP_K
    assert not {hit["id"] for hit in page} & set(batch["ids"]), (
        "the search returned a record the stopped add had not installed"
    )
    assert result.total_inserted == len(batch["ids"]), result.errors
    assert len(index) == RECORDS + len(batch["ids"])


def test_a_training_inside_add_runs_with_the_interpreter_released():
    """A training that `add()` sets off runs with the interpreter released.
    Stopped after its codebook is installed and before the graph is rebuilt
    over the codes, it lets this thread search the index and release it, and
    the index is quantized once the add returns."""
    index = quantized_index(TRAINING_SIZE - 50)
    assert not index.is_quantized(), "the index trains inside the add below"
    batch = records("t", 50, seed=4)
    reached, released, page, result = stop_an_add(
        index, batch, "training:before_rebuild"
    )
    assert reached == "training:before_rebuild", (
        "the training inside add() never reached training:before_rebuild, and "
        f"the pause saw {reached!r}"
    )
    assert released, (
        "the training inside add() held the interpreter at its pause, so no "
        f"other Python thread ran before the pause gave up after {LIMIT} seconds"
    )
    assert 0 < len(page) <= TOP_K
    assert result.total_inserted == len(batch["ids"]), result.errors
    assert index.is_quantized()


# ------------------------------------------------------------
# A cheap read releases the interpreter only to wait for a writer
# ------------------------------------------------------------

# The reads whose guard a writer stopped at `insert:after_name` holds, being
# the id store or the columns, and on a trained index the dense space. Each
# names the call as it reaches its pause, the read, and what the read gives
# once the writer's record is in, from the count of records before it.
WAITING_READS = [
    SimpleNamespace(
        name="len", trained=False, operation="len()",
        read=lambda index: len(index),
        holds=lambda value, count: value == count + 1,
    ),
    SimpleNamespace(
        name="contains", trained=False, operation="contains()",
        read=lambda index: index.contains(NEW_ID),
        holds=lambda value, count: value is True,
    ),
    SimpleNamespace(
        name="in", trained=False, operation="contains()",
        read=lambda index: NEW_ID in index,
        holds=lambda value, count: value is True,
    ),
    SimpleNamespace(
        name="info", trained=False, operation="info()",
        read=lambda index: index.info(),
        holds=lambda value, count: f"vectors={count + 1}" in value,
    ),
    SimpleNamespace(
        name="indexed_fields", trained=False, operation="indexed_fields",
        read=lambda index: index.indexed_fields,
        holds=lambda value, count: value == ["kind"],
    ),
    SimpleNamespace(
        name="is_quantized", trained=True, operation="is_quantized()",
        read=lambda index: index.is_quantized(),
        holds=lambda value, count: value is True,
    ),
    SimpleNamespace(
        name="get_storage_mode", trained=True, operation="get_storage_mode()",
        read=lambda index: index.get_storage_mode(),
        holds=lambda value, count: value == "quantized_active",
    ),
]


@pytest.mark.parametrize("case", WAITING_READS, ids=[case.name for case in WAITING_READS])
def test_a_cheap_read_releases_the_interpreter_to_wait_for_a_writer(case):
    """A read whose guard a writer holds waits for the writer with the
    interpreter released.

    A writer thread stops at `insert:after_name` under its four write guards.
    The main thread makes the read, which finds its guard held and stops at
    the start of the released part of its call. A third Python thread
    releases the read and then the writer, and the writer's release finds it
    still waiting, so the read waited for the writer and never held the
    interpreter. The read then returns what the index gives once the
    writer's record is in.
    """
    writer_pause = new_pause()
    read_pause = new_pause()
    index = quantized_index(TRAINING_SIZE) if case.trained else plain_index()
    if case.trained:
        assert index.is_quantized(), "the read needs a trained index"
    count = len(index)

    def write():
        writer_pause.arm_at("insert:after_name")
        try:
            return index.add(
                {"ids": [NEW_ID], "vectors": records("w", 1, seed=5)["vectors"],
                 "metadatas": [{"kind": 0}]}
            )
        finally:
            Pause.disarm()

    def release_both():
        reached = read_pause.wait_reached()
        read_released = read_pause.release()
        writer_released = writer_pause.release()
        return reached, read_released, writer_released

    writer = Worker(write).start()
    releaser = None
    value = None
    try:
        writer_reached = writer_pause.wait_reached()
        if writer_reached is not None:
            releaser = Worker(release_both).start()
            read_pause.arm_next_call()
            value = case.read(index)
    finally:
        Pause.disarm()
        read_pause.release()
        writer_pause.release()
        if releaser is not None:
            releaser.finish()
        writer.finish()
    assert writer_reached == "insert:after_name", (
        f"the writer never stopped under its write guards, and its pause saw "
        f"{writer_reached!r}"
    )
    reached, read_released, writer_released = releaser.result()
    added = writer.result()
    assert reached == case.operation, (
        f"{case.name} never reached the released part of its call while a "
        f"writer held its guard, and the pause saw {reached!r}"
    )
    assert read_released, (
        f"{case.name} held the interpreter at the pause where it waits for the "
        f"writer, so no other Python thread ran before the pause gave up after "
        f"{LIMIT} seconds"
    )
    assert writer_released, (
        f"the writer was not waiting once {case.name} was released, so "
        f"{case.name} held the interpreter while it waited for the writer"
    )
    assert case.holds(value, count), (
        f"{case.name} returned {value!r}, which is not what the index gives "
        f"once the writer's record is in"
    )
    assert added.total_inserted == 1, added.errors


# Every read that keeps the interpreter while its guards are free, and every
# call that keeps it throughout, as (case id, the call).
FREE_READS = [
    ("get_quantization_info", lambda index: index.get_quantization_info()),
    ("get_vector_count", lambda index: index.get_vector_count()),
    ("is_quantized", lambda index: index.is_quantized()),
    ("can_use_quantization", lambda index: index.can_use_quantization()),
    ("get_training_progress", lambda index: index.get_training_progress()),
    ("training_vectors_needed", lambda index: index.training_vectors_needed()),
    ("get_storage_mode", lambda index: index.get_storage_mode()),
    ("journal_path", lambda index: index.journal_path),
    ("identity", lambda index: index.identity),
    ("len", lambda index: len(index)),
    ("in", lambda index: "q0" in index),
    ("indexed_fields", lambda index: index.indexed_fields),
    ("contains", lambda index: index.contains("q0")),
    ("get_metadata", lambda index: index.get_metadata("owner")),
    ("get_all_metadata", lambda index: index.get_all_metadata()),
    ("info", lambda index: index.info()),
]
HELD_CALLS = [
    ("has_quantization", lambda index: index.has_quantization()),
    ("get_space", lambda index: index.get_space()),
    ("is_training_ready", lambda index: index.is_training_ready()),
    ("dim", lambda index: index.dim),
    ("space", lambda index: index.space),
    ("m", lambda index: index.m),
    ("ef_construction", lambda index: index.ef_construction),
    ("expected_size", lambda index: index.expected_size),
    ("recovery", lambda index: index.recovery),
    ("get_performance_info", lambda index: index.get_performance_info()),
]


@pytest.fixture(scope="module")
def still_index():
    """A trained index with an indexed field and an index-level key, which no
    check writes to."""
    index = quantized_index(TRAINING_SIZE)
    assert index.is_quantized()
    return index


@pytest.mark.parametrize(
    "name, call", FREE_READS + HELD_CALLS,
    ids=[name for name, _ in FREE_READS + HELD_CALLS],
)
def test_a_call_with_nothing_writing_keeps_the_interpreter(still_index, name, call):
    """With nothing writing, a read of free guards and a call of constant work
    reach no released part of a call, so each keeps the interpreter. The
    pause's limit is 0, so a call that reached it would not wait, and the
    check rests on no timing."""
    pause = new_pause(limit=0)
    pause.arm_next_call()
    try:
        call(still_index)
    finally:
        Pause.disarm()
    assert pause.reached is None, (
        f"{name} reached the released part of its call, as {pause.reached!r}, "
        f"with nothing writing"
    )


# ============================================================================
# A fork while a call holds the mutation guard
# ============================================================================

@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
def test_a_child_forked_while_a_call_holds_the_mutation_guard_waits_on_it(tmp_path):
    """A child forked while another thread's `add()` holds the mutation
    guard of a journaled index inherits that guard held, by a thread that
    does not exist in the child, so the child's own `add()` waits on it
    until the child's alarm ends the child. The refusal of every mutation
    in a forked child holds where the fork is made while no call on the
    index runs, which `tests/test_lock.py` holds. The parent's call goes on
    once the pause lets it go."""
    held = new_pause()
    index = VectorDatabase().create("hnsw", dim=DIM, expected_size=50)
    index.journal_to(str(tmp_path / "forked.zdb"))

    def paused_add():
        held.arm_at("add:before_installs")
        return index.add({"ids": ["held"], "embeddings": np.zeros((1, DIM), dtype=np.float32)})

    worker = Worker(paused_add).start()
    try:
        assert held.wait_reached() == "add:before_installs"
        pid = os.fork()
        if pid == 0:
            # The child ends here whatever its call does, and the alarm
            # ends it at the default action whatever handler it inherited.
            code = 1
            try:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.alarm(5)
                index.add({"ids": ["child"], "embeddings": np.zeros((1, DIM), dtype=np.float32)})
                code = 0
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
    finally:
        held.release()
        worker.finish()
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGALRM, status
    assert worker.result().is_success()


# ------------------------------------------------------------
# A generated id against a record installed while its add waits
# ------------------------------------------------------------


def test_a_generated_id_moves_past_a_vec_id_installed_while_its_add_waited():
    """`add()` issues a generated id while it parses and takes the mutation
    guard after, with the interpreter released. Stopped before the guard, it
    lets this thread install a record under that id, and the stopped add's
    record then takes the next generated id, so the record installed here
    keeps its metadata."""
    pause = new_pause()
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)

    def add():
        pause.arm_at("add:before_guard")
        try:
            return index.add([{"values": [1.0, 0.0], "metadata": {"who": "generated"}}])
        finally:
            Pause.disarm()

    adder = Worker(add).start()
    named = None
    try:
        reached = pause.wait_reached()
        if reached is not None:
            named = index.add({"id": "vec_1", "values": [0.0, 1.0],
                               "metadata": {"who": "named"}})
    finally:
        pause.release()
        adder.finish()
    added = adder.result()
    assert reached == "add:before_guard", (
        f"add() never reached add:before_guard, and the pause saw {reached!r}"
    )
    assert named.ids == ["vec_1"], named.errors
    assert added.errors == []
    assert added.ids == ["vec_2"], "the generated id was not moved past vec_1"
    held = {r["id"]: r["metadata"] for r in index.get_records(["vec_1", "vec_2"],
                                                              return_vector=False)}
    assert held == {"vec_1": {"who": "named"}, "vec_2": {"who": "generated"}}, held
    assert len(index) == 2


# ============================================================================
# The creation and the drop of an index
# ============================================================================


@pytest.mark.parametrize("quantization", [None, PQ, {"type": "int8"}], ids=["raw", "pq", "int8"])
def test_create_builds_the_index_with_the_interpreter_released(quantization):
    """`create()` builds the index in the released part of its call. The main
    thread stops there, and a second Python thread runs and releases it while
    it waits, then the call returns the index."""
    pause = new_pause()
    releaser = Worker(lambda: release_once_reached(pause)).start()
    try:
        pause.arm_next_call()
        index = VectorDatabase().create("hnsw", dim=DIM, quantization_config=quantization)
    finally:
        Pause.disarm()
        pause.release()
        releaser.finish()
    assert releaser.result() == ("create()", True)
    assert index.dim == DIM


def test_an_index_drops_with_the_interpreter_released():
    """The drop of an index waits for the thread that syncs its journal, so
    other Python threads run beside it."""
    pause = new_pause()
    held = [plain_index()]
    releaser = Worker(lambda: release_once_reached(pause)).start()
    try:
        pause.arm_next_call()
        held.clear()
    finally:
        Pause.disarm()
        pause.release()
        releaser.finish()
    assert releaser.result() == ("drop", True)


# ============================================================================
# A log record of a thread that has released the interpreter
# ============================================================================


def run_beside_its_own_pipe(script, cwd):
    """Run `script` after `OWN_PIPE` in a fresh interpreter in `cwd`, with the
    engine's records on stderr."""
    if Pause is None:
        pytest.fail(MISSING, pytrace=False)
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("ZEUSDB_") and name != "RUST_LOG"}
    env.update(ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_TARGET="stderr", ZEUSDB_LOG_FORMAT="human")
    program = subprocess.run([sys.executable, "-c", OWN_PIPE + script], cwd=cwd, env=env,
                             capture_output=True, text=True, timeout=JOIN_LIMIT + LIMIT)
    assert program.returncode == 0, (program.stdout, program.stderr[-2000:])


def test_a_record_is_written_where_the_interpreter_was_released_without_a_mark(tmp_path):
    """The writer of a record asks Python whether its thread holds the
    interpreter, and neither ends the process nor waits for the interpreter
    where the thread released it by itself."""
    run_beside_its_own_pipe("""
from zeusdb_vector_database import _engine
lines = beside_a_full_pipe(_engine._record_beside_release)
assert sum("A record beside the release" in line for line in lines) == 1, lines
os._exit(0)
""", tmp_path)


def test_a_record_is_written_where_a_released_call_took_the_interpreter_back(tmp_path):
    """A released part of a call can take the interpreter back, and a record
    that it makes then is written with the interpreter released."""
    run_beside_its_own_pipe("""
from zeusdb_vector_database import _engine
lines = beside_a_full_pipe(_engine._record_in_attach)
assert sum("A record in an attach" in line for line in lines) == 1, lines
os._exit(0)
""", tmp_path)


# ============================================================================
# A fork while a thread is inside the log filter, or at its end
# ============================================================================


_BESIDE_A_THREAD = """
import ctypes, os, signal, sys, threading
import numpy as np
from zeusdb_vector_database import VectorDatabase, _engine
index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
index.add({"ids": ["a", "b"], "embeddings": np.eye(2, dtype=np.float32)})

def search(top_k):
    index.search(np.eye(2, dtype=np.float32), top_k=top_k)

def fork():
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(20)
    return child

def code_of(child):
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])

"""


def searches_logged(script, cwd):
    """Run `script` in a program whose log filter names the span of the pause, by
    a pattern for its field, and the one of a search for several vectors. Return
    what it prints, and the `top_k` of each such search that the log says is
    complete."""
    if Pause is None:
        pytest.fail(MISSING, pytrace=False)
    env = {name: value for name, value in os.environ.items() if not name.startswith("ZEUSDB_")}
    env.update(RUST_LOG="[with_a_pause{value=pau.*}]=error,[search_batch]=debug",
               ZEUSDB_LOG_TARGET="stderr", ZEUSDB_LOG_FORMAT="json")
    program = subprocess.run([sys.executable, "-W", "ignore", "-c", _BESIDE_A_THREAD + script], cwd=cwd, env=env,
                             capture_output=True, text=True, timeout=JOIN_LIMIT + LIMIT)
    assert program.returncode == 0, (program.stdout, program.stderr[-2000:])
    return program.stdout, [record["span"]["top_k"] for record in map(json.loads, program.stderr.splitlines())
                            if record["fields"].get("operation") == "batch_search_complete"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("later, in_a_child", [(False, False), (True, False), (True, True)],
                         ids=["as-made", "after-that", "in-a-child"])
def test_a_search_goes_on_while_a_thread_is_inside_a_filter_that_names_a_span(tmp_path, later, in_a_child):
    """A thread is inside the log filter where the filter reads a field of a
    span, as the span is made or after that. It stays there while the program
    forks and the child searches, writes its record and ends, and while the
    parent searches. In the second and the third case the parent has searched
    before, and in the third the program is itself a forked child."""
    printed, logged = searches_logged(f"""
if {in_a_child}:
    first = fork()
    if first:
        os._exit(code_of(first))
if {later}:
    search(3)
pause = _engine._Pause({LIMIT})
def inside():
    pause.arm_next_call()
    _engine._span_with_a_pause({later})
thread = threading.Thread(target=inside)
thread.start()
assert pause.wait_reached() == "a field of a span"
child = fork()
if child == 0:
    search(1)
    sys.exit()
ended = code_of(child)
search(2)
print("the child ended with", ended, "and the thread was inside", pause.release(), flush=True)
thread.join()
os._exit(0)
""", tmp_path)
    assert printed == "the child ended with 0 and the thread was inside True\n"
    assert logged == [3] * later + [1, 2]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("end", ["os._exit(0)", "sys.exit()", "ctypes.CDLL(None).exit(0)"],
                         ids=["at-once", "python", "exit"])
def test_a_child_logs_and_ends_while_a_thread_of_its_parent_ends(tmp_path, end):
    """A thread that has logged is at its end, and waits there if it asks for
    memory. The program forks, and a new thread of the child searches and writes
    its record. Then the child ends, at once, as a Python program does or by
    `exit()` of the C library."""
    printed, logged = searches_logged(f"""
search(3)
_engine._end_a_thread()
child = fork()
if child == 0:
    thread = threading.Thread(target=search, args=(1,))
    thread.start()
    thread.join()
    {end}
print("the child ended with", code_of(child), flush=True)
_engine._let_it_end()
search(2)
os._exit(0)
""", tmp_path)
    assert printed == "the child ended with 0\n"
    assert logged == [3, 1, 2]
