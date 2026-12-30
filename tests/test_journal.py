"""The journal beside a directory, from Python.

`journal_to`, `checkpoint`, the `journal_path` property, the three
durabilities, the arguments `load` takes for a journal, the `recovery`
property, and the keys a journaled index reports. The engine's own tests hold
the crash matrix, the interval thread's lifetime and what a failed commit
leaves; what is here is the surface a caller reaches, and the one rule a
caller acts on most, being that a save without a journal writes nothing of
one.

The journal is a directory of segments beside the directory. Every call's
records are closed by a commit record, which takes a sequence like any
other, so a call of four records reaches five sequences. A journaled index
holds the directory's lock for its life, so a test lets go of one before it
loads the directory again.
"""

import contextlib
import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest
from helpers import repair_manifest
from zeusdb_vector_database import VectorDatabase

DIM = 8
SEGMENT_HEADER_BYTES = 128


def build(n=0, **kw):
    kw.setdefault("expected_size", 200)
    index = VectorDatabase().create("hnsw", dim=DIM, **kw)
    if n:
        add(index, 0, n)
    return index


def add(index, start, stop):
    rng = np.random.default_rng(start + 1)
    result = index.add({
        "ids": [f"r{i}" for i in range(start, stop)],
        "embeddings": rng.standard_normal((stop - start, DIM)).astype(np.float32),
        "metadatas": [{"i": i} for i in range(start, stop)],
    })
    assert result.is_success(), result.errors
    return result


def manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def journal_keys(index):
    return {k: v for k, v in index.get_stats().items() if k.startswith("journal_")}


def journal_of(path):
    return path.parent / (path.name + ".zdbjournal")


def segments(path):
    """Every segment of the journal beside `path`, by name, with its bytes."""
    return {p.name: p.read_bytes() for p in sorted(journal_of(path).glob("*.zdbseg"))}


def put_back(path, held):
    """Leave the segments `held`, by name, in the journal beside `path` alone."""
    for name in segments(path):
        (journal_of(path) / name).unlink()
    for name, data in held.items():
        (journal_of(path) / name).write_bytes(data)


def journal_size(path):
    return sum(len(b) for b in segments(path).values())


def without_its_segments(path, sequence):
    """Write a journaled directory at `path` and take every segment out of its
    journal. The last save holds two records, at `sequence`, which is 0 or 3,
    and the segments hold two more. Returns the segments by name."""
    index = build(0 if sequence else 2)
    index.journal_to(str(path))
    if sequence:
        add(index, 0, 2)
        index.checkpoint()
    add(index, 2, 4)
    del index
    gc.collect()
    assert manifest(path)["journal"]["sequence"] == sequence
    taken = segments(path)
    for name in taken:
        (journal_of(path) / name).unlink()
    return taken


def date_manifest(path, seconds):
    """Put the time of the manifest at `path` this many seconds after that of the
    journal's directory beside it."""
    time = journal_of(path).stat().st_mtime_ns + seconds * 10**9
    os.utime(path / "manifest.json", ns=(time, time))


# ------------------------------------------------------------
# The journal is opt-in
# ------------------------------------------------------------
def test_a_save_without_a_journal_writes_nothing_of_one(tmp_path):
    """create() and save() write no journal, no journal record in the
    manifest, no journal among the features it lists, and nothing about a
    journal in the stats or the info line. The lock file a save takes sits
    beside the directory."""
    index = build(5)
    path = tmp_path / "plain.zdb"
    index.save(str(path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plain.zdb", "plain.zdb.zdblock"]
    m = manifest(path)
    assert m["features"] == {}
    assert "journal" not in m
    assert index.journal_path is None
    assert journal_keys(index) == {}
    assert "journal" not in index.info()
    loaded = VectorDatabase().load(str(path))
    assert loaded.journal_path is None
    assert journal_keys(loaded) == {}


# ------------------------------------------------------------
# journal_to
# ------------------------------------------------------------
def test_journal_to_writes_the_checkpoint_and_the_sibling(tmp_path):
    index = build(3)
    path = tmp_path / "j.zdb"
    journal = journal_of(path)
    assert index.journal_to(str(path)) is None
    assert path.is_dir() and journal.is_dir()
    assert list(segments(path)) == ["00000000000000000001.zdbseg"]
    assert journal_size(path) == SEGMENT_HEADER_BYTES
    assert (tmp_path / "j.zdb.zdblock").is_file()
    m = manifest(path)
    assert m["format_version"] == "5.0.0"
    assert m["features"] == {"journal": "incompatible"}
    assert m["journal"]["file"] == "j.zdb.zdbjournal"
    assert m["journal"]["sequence"] == 0
    assert m["identity"]["sequence"] == 0
    assert len(m["journal"]["collection_id"]) == 32
    assert index.journal_path == str(journal)
    assert journal_keys(index) == {
        "journal_durability": "call",
        "journal_sequence": "0",
        "journal_records": "0",
        "journal_bytes": str(SEGMENT_HEADER_BYTES),
        "journal_segments": "1",
    }
    assert "journal=call" in index.info()

    # Every mutation from now on is a record in the journal.
    add(index, 3, 7)
    keys = journal_keys(index)
    assert keys["journal_records"] == "4"
    assert keys["journal_sequence"] == "0"
    assert int(keys["journal_bytes"]) > SEGMENT_HEADER_BYTES
    assert journal_size(path) == int(keys["journal_bytes"])

    with pytest.raises(RuntimeError) as refused:
        index.journal_to(str(tmp_path / "second.zdb"))
    assert str(refused.value) == (
        f"This index already has a journal at {journal}, so journal_to() does not open a second "
        "one. Call checkpoint() to save the index, or backup() to write a copy into another "
        "directory."
    )
    assert not (tmp_path / "second.zdb").exists()


def test_a_journal_to_beside_a_journal_that_holds_records_is_refused_and_writes_nothing(tmp_path):
    """A journal_to() into a directory whose journal holds records, here
    another index's past its checkpoint, raises RuntimeError and writes
    nothing, the lock file among it. The index stays unjournaled and takes
    changes, and the directory loads with every record its journal holds."""
    path = tmp_path / "theirs.zdb"
    theirs = build(10)
    theirs.journal_to(str(path))
    add(theirs, 10, 15)
    del theirs
    gc.collect()
    before = {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    ours = build(3)
    with pytest.raises(RuntimeError, match="A journal sits beside"):
        ours.journal_to(str(path))
    assert {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()} == before
    assert ours.journal_path is None
    add(ours, 3, 5)
    assert len(VectorDatabase().load(str(path))) == 15


def test_a_journaled_index_reopens_with_what_the_journal_holds(tmp_path):
    """Everything since the checkpoint is replayed by load, and a checkpoint
    rolls the journal onto one empty segment."""
    index = build(2)
    path = tmp_path / "replay.zdb"
    index.journal_to(str(path))
    add(index, 2, 6)
    assert index.remove_point("r0")
    assert index.update_metadata("r1", {"i": 100, "tag": "moved"})
    expected = index.get_records(["r1"], return_vector=True)
    del index
    gc.collect()

    loaded = VectorDatabase().load(str(path))
    assert len(loaded) == 5
    assert "r0" not in loaded
    assert loaded.get_records(["r1"], return_vector=True) == expected
    keys = journal_keys(loaded)
    assert keys["journal_durability"] == "call"
    assert keys["journal_sequence"] == "0"
    assert keys["journal_records"] == "6", "four inserts, a removal and a replacement"

    assert loaded.checkpoint() is None
    keys = journal_keys(loaded)
    assert keys["journal_sequence"] == "9", "six records and three commits"
    assert keys["journal_records"] == "0"
    assert keys["journal_bytes"] == str(SEGMENT_HEADER_BYTES)
    assert keys["journal_segments"] == "1"
    assert manifest(path)["journal"]["sequence"] == 9
    assert list(segments(path)) == ["00000000000000000010.zdbseg"]
    del loaded
    gc.collect()

    again = VectorDatabase().load(str(path))
    assert len(again) == 5
    assert journal_keys(again)["journal_records"] == "0"


def test_a_journaled_directory_is_held_by_the_index_that_journals_it(tmp_path):
    """A second index on a directory another one journals is refused, in
    this process as in another, and opens once the first lets it go."""
    index = build(2)
    path = tmp_path / "held.zdb"
    index.journal_to(str(path))
    with pytest.raises(RuntimeError, match="is held by"):
        VectorDatabase().load(str(path))
    with pytest.raises(RuntimeError, match="is held by"):
        VectorDatabase().load(str(path), checkpoint_only=True)
    with pytest.raises(RuntimeError, match="A journal sits beside"):
        build(1).save(str(path))
    add(index, 2, 3)
    del index
    gc.collect()
    assert len(VectorDatabase().load(str(path))) == 3


def test_checkpoint_needs_a_journal_and_save_takes_the_journals_directory(tmp_path):
    plain = build(2)
    with pytest.raises(RuntimeError, match="no journal"):
        plain.checkpoint()

    index = build(2)
    path = tmp_path / "home.zdb"
    index.journal_to(str(path))
    with pytest.raises(RuntimeError, match="journal"):
        index.save(str(tmp_path / "elsewhere.zdb"))
    assert not (tmp_path / "elsewhere.zdb").exists()
    add(index, 2, 4)
    index.save(str(path))
    assert journal_keys(index)["journal_sequence"] == "3", "two records and a commit"


def test_a_save_beside_a_journal_it_does_not_record_to_is_refused_and_writes_nothing(tmp_path):
    """save() into a directory whose journal holds records raises RuntimeError
    and writes nothing, the lock file among it, for the index opened from
    that directory with load(checkpoint_only=True) and for another. The index
    saves into another path, and the directory loads with every record its
    journal holds."""
    path = tmp_path / "theirs.zdb"
    theirs = build(10)
    theirs.journal_to(str(path))
    add(theirs, 10, 15)
    del theirs
    gc.collect()
    opened = VectorDatabase().load(str(path), checkpoint_only=True)
    before = {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    for index in (opened, build(3)):
        with pytest.raises(RuntimeError, match="A journal sits beside") as refused:
            index.save(str(path))
        assert str(journal_of(path)) in str(refused.value)
        assert {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()} == before
    opened.save(str(tmp_path / "copy.zdb"))
    assert len(VectorDatabase().load(str(tmp_path / "copy.zdb"))) == 10
    assert len(VectorDatabase().load(str(path))) == 15


# ------------------------------------------------------------
# A journal that holds no segment
# ------------------------------------------------------------
@pytest.mark.parametrize("repair", [False, True])
@pytest.mark.parametrize("sequence, seconds", [(0, -3600), (3, -3600), (3, 0), (3, 3600)])
def test_a_directory_whose_journal_lost_its_segments_is_refused(tmp_path, sequence, seconds,
                                                                repair):
    """Where a segment had been written in a journal that holds none, load()
    raises FileNotFoundError, with repair=True and without it, and writes
    nothing. The last save opens with load(checkpoint_only=True), and with the
    segment put back every record loads."""
    path = tmp_path / "lost.zdb"
    taken = without_its_segments(path, sequence)
    date_manifest(path, seconds)
    with pytest.raises(FileNotFoundError) as refused:
        VectorDatabase().load(str(path), repair=repair)
    message = str(refused.value)
    assert message.startswith(
        f"The directory {path} was saved with a journal, and the journal at {journal_of(path)} "
        f"holds no segment. Any change after sequence {sequence} was in a segment")
    assert "load(checkpoint_only=True)" in message and "journal_to()" in message
    assert segments(path) == {}
    assert len(VectorDatabase().load(str(path), checkpoint_only=True)) == 2
    for name, held in taken.items():
        (journal_of(path) / name).write_bytes(held)
    assert len(VectorDatabase().load(str(path), repair=repair)) == 4


def test_a_directory_whose_journal_lost_its_segments_is_journaled_again(tmp_path):
    """After load() is refused for the segments the journal lost,
    load(checkpoint_only=True) and then journal_to() at the same path journal
    the index again from its last save."""
    path = tmp_path / "again.zdb"
    without_its_segments(path, 3)
    with pytest.raises(FileNotFoundError, match="holds no segment"):
        VectorDatabase().load(str(path))
    index = VectorDatabase().load(str(path), checkpoint_only=True)
    index.journal_to(str(path))
    add(index, 4, 7)
    del index
    gc.collect()
    assert len(VectorDatabase().load(str(path))) == 5


def test_a_journal_that_stopped_before_its_first_segment_opens_with_a_warning(tmp_path):
    """A journal_to() that stopped once its save was in place leaves a journal
    that holds no segment and did not change after the save. load() opens
    what the save wrote with a RuntimeWarning that names the journal, and the
    index records its changes there. The next load() gives no warning."""
    path = tmp_path / "stopped.zdb"
    without_its_segments(path, 0)
    date_manifest(path, 3600)
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(", so ")[0] for w in warned] == [
        f"The journal of the directory {path} at {journal_of(path)} holds no segment"]
    assert len(loaded) == 2
    add(loaded, 4, 7)
    del loaded
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == 5


# ------------------------------------------------------------
# A journal that may hold, or may have held, a change the index misses
# ------------------------------------------------------------
@pytest.mark.parametrize("length", [0, 60])
def test_a_journal_that_ends_in_a_segment_with_no_whole_header_opens_with_a_warning(tmp_path,
                                                                                   length):
    """A journal whose last segment is empty or ends inside its header opens with
    every change before that segment, and load() gives a RuntimeWarning that
    names it. The next load() gives none, and with the whole segment put back
    every record loads."""
    path = tmp_path / "cut.zdb"
    [(name, held)] = without_its_segments(path, 3).items()
    segment = journal_of(path) / name
    segment.write_bytes(held[:length])
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(", so ")[0] for w in warned] == [
        f"The journal of the directory {path} ends in a segment with no whole header, {segment}"]
    assert len(loaded) == 2
    del loaded
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == 2
        segment.write_bytes(held)
        assert len(VectorDatabase().load(str(path))) == 4


def test_a_journal_with_only_segments_of_an_earlier_save_opens_with_a_warning(tmp_path):
    """A journal that holds only segments of an earlier save, in a folder that
    changed after the last one, opens with what the last save wrote, and
    load() gives a RuntimeWarning that names the journal. The load moves no
    segment that holds no record. With the segments of the last save put back
    every record loads."""
    path = tmp_path / "earlier.zdb"
    index = build(2)
    index.journal_to(str(path))
    earlier = segments(path)
    add(index, 2, 4)
    index.checkpoint()
    add(index, 4, 6)
    del index
    gc.collect()
    last = segments(path)
    put_back(path, earlier)
    date_manifest(path, -3600)
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(", so ")[0] for w in warned] == [
        f"The journal of the directory {path} at {journal_of(path)} holds only segments of an "
        f"earlier save"]
    assert len(loaded) == 4
    assert not (journal_of(path) / "quarantine").exists()
    del loaded
    gc.collect()
    put_back(path, last)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == 6


def beside_the_segments_of_the_save_before(path, seconds):
    """Write a journaled directory of four records at `path`, whose journal
    holds the segment that follows the save before the last one alone. The
    time of the manifest is this many seconds after that of the journal's
    directory. Returns that segment by name, with its bytes, the folder that a
    load moves it into, and the snapshot of the save it follows."""
    index = build(2)
    index.journal_to(str(path))
    snapshot = manifest(path)["identity"]["snapshot"]
    add(index, 2, 4)
    earlier = segments(path)
    index.checkpoint()
    del index
    gc.collect()
    put_back(path, earlier)
    date_manifest(path, seconds)
    return earlier, journal_of(path) / "quarantine" / f"{snapshot}-aside", snapshot


def test_segments_of_another_save_go_into_the_quarantine_with_a_warning(tmp_path):
    """Segments of another save that no stopped save explains go whole into a
    folder of the journal's quarantine, and load() gives a RuntimeWarning that
    names the folder and says how to get at the changes in it. The next load
    gives no warning and leaves the folder as it is."""
    path = tmp_path / "moved.zdb"
    earlier, folder, snapshot = beside_the_segments_of_the_save_before(path, -3600)
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message) for w in warned] == [
        f"The journal of the directory {path} at {journal_of(path)} held segment files of "
        f"another save, and nothing on the disk shows that the directory holds every change in "
        f"them. They are in {folder} now, and this load replayed nothing from them. If a save "
        f"stopped or failed before it deleted those files, or the system did not let it delete "
        f"them, nothing is missing, and you can delete that folder. If segment files of this "
        f"journal were removed or replaced, drop this index, put them back over any of the same "
        f"name, and load the directory again. To get the changes in that folder, find the "
        f"directory whose manifest.json has \"snapshot\": \"{snapshot}\", put it at another "
        f"path, move the files into a folder beside it with the same name and .zdbjournal at the "
        f"end, and load that path."]
    assert len(loaded) == 4
    del loaded
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == 4
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == earlier


def test_a_stopped_save_gives_a_log_record_and_no_warning(tmp_path):
    """The segments that a save leaves which stopped before it deleted them go
    whole into the same folder. The load writes one log record at warning that
    names it, and gives no warning."""
    path = tmp_path / "stopped.zdb"
    earlier, folder, _ = beside_the_segments_of_the_save_before(path, 3600)
    code = (
        "import sys, warnings\n"
        "from zeusdb_vector_database import VectorDatabase\n"
        "warnings.simplefilter('error')\n"
        "print(len(VectorDatabase().load(sys.argv[1])))\n")
    env = dict(os.environ, ZEUSDB_LOG_LEVEL="warning", ZEUSDB_LOG_TARGET="stderr",
               ZEUSDB_LOG_FORMAT="json")
    ran = subprocess.run([sys.executable, "-c", code, str(path)], env=env, capture_output=True,
                         text=True, encoding="utf-8", timeout=120)
    assert (ran.returncode, ran.stdout) == (0, "4\n"), ran.stderr
    [record] = [json.loads(line) for line in ran.stderr.splitlines()]
    assert record["level"] == "WARN"
    fields = record["fields"]
    assert fields["operation"] == "journal_set_aside"
    assert fields["quarantine"] == str(folder)
    assert fields["segments"] == str([int(name.split(".")[0]) for name in earlier])
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == earlier


def beside_the_journal_of_a_later_save(path):
    """Write a journaled directory of two records at `path`, being an earlier
    copy put back beside a journal that a later save started again. Returns
    the start of the warning that a load of it gives."""
    index = build()
    index.journal_to(str(path))
    add(index, 0, 2)
    index.checkpoint()
    earlier = path.with_name("earlier.zdb")
    shutil.copytree(path, earlier)
    add(index, 2, 4)
    index.checkpoint()
    del index
    gc.collect()
    shutil.rmtree(path)
    earlier.rename(path)
    assert [int(name.split(".")[0]) for name in segments(path)] == [7]
    return (f"The directory {path} holds the changes up to sequence 3, and so does the index. Its "
            f"journal at {journal_of(path)} follows a later save, at sequence 6")


def test_a_directory_put_back_beside_the_journal_of_a_later_save_opens_with_a_warning(tmp_path):
    """An earlier copy of a directory, put back beside a journal that a later
    save started again, opens with what the copy holds, and load() gives a
    RuntimeWarning that names the sequence of both saves. The next load gives
    no warning."""
    path = tmp_path / "put-back.zdb"
    named = beside_the_journal_of_a_later_save(path)
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(", and holds none")[0] for w in warned] == [named]
    assert len(loaded) == 2
    assert [int(name.split(".")[0]) for name in segments(path)] == [4]
    add(loaded, 4, 5)
    del loaded
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == 3


def test_a_process_that_ends_at_the_warning_of_a_load_leaves_it_to_the_next_load(tmp_path):
    """Where a process ends as load() gives the warning of a later save, the
    directory opens again with every record and the same warning."""
    path = tmp_path / "put-back.zdb"
    named = beside_the_journal_of_a_later_save(path)
    code = (
        "import os, sys, warnings\n"
        "from zeusdb_vector_database import VectorDatabase\n"
        "warnings.showwarning = lambda *given, **more: os._exit(23)\n"
        "VectorDatabase().load(sys.argv[1])\n")
    for _ in range(2):
        ran = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                             text=True, encoding="utf-8", timeout=120)
        assert ran.returncode == 23, ran.stderr
        assert [int(name.split(".")[0]) for name in segments(path)] == [4, 7]
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(", and holds none")[0] for w in warned] == [named]
    assert len(loaded) == 2
    assert [int(name.split(".")[0]) for name in segments(path)] == [4]


def test_a_load_whose_warning_is_raised_as_an_error_leaves_a_directory_that_opens(tmp_path):
    """Where a filter turns the warning of a later save into an error, load()
    raises it, and the next load opens the directory with every record."""
    path = tmp_path / "put-back.zdb"
    named = beside_the_journal_of_a_later_save(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning) as raised:
            VectorDatabase().load(str(path))
        assert str(raised.value).startswith(named), str(raised.value)
        del raised
        gc.collect()
        assert len(VectorDatabase().load(str(path))) == 2


def test_each_warning_of_a_repair_beside_a_later_journal_is_raised_once(tmp_path):
    """Where a filter turns warnings into errors, a repair beside the journal
    of a later save raises what it set aside, the next load raises the later
    save, and the one after opens the directory with every record."""
    path = tmp_path / "put-back.zdb"
    named = beside_the_journal_of_a_later_save(path)
    (journal_of(path) / f"{1:020d}.zdbseg").write_bytes(b"\x07" * 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for repair, start in ((True, f"The journal of the directory {path} was damaged"),
                              (False, named)):
            with pytest.raises(RuntimeWarning) as raised:
                VectorDatabase().load(str(path), repair=repair)
            assert str(raised.value).startswith(start), str(raised.value)
            del raised
            gc.collect()
        assert len(VectorDatabase().load(str(path))) == 2


def test_a_directory_put_back_beside_a_later_journal_that_does_not_read_is_refused(tmp_path):
    """An earlier copy of a directory, put back beside the journal of a later
    save whose first record does not read, is refused with RuntimeError, with
    repair=True as well, and the journal stays as it was. The error names the
    two ways on. load(checkpoint_only=True) opens what the copy holds, and with
    the directory of the later save back, load(repair=True) opens what that
    save wrote."""
    path = tmp_path / "put-back.zdb"
    index = build()
    index.journal_to(str(path))
    add(index, 0, 2)
    index.checkpoint()
    shutil.copytree(path, tmp_path / "earlier.zdb")
    add(index, 2, 4)
    index.checkpoint()
    add(index, 4, 5)
    add(index, 5, 6)
    del index
    gc.collect()
    path.rename(tmp_path / "later.zdb")
    (tmp_path / "earlier.zdb").rename(path)
    (name, data), = segments(path).items()
    data = bytearray(data)
    data[SEGMENT_HEADER_BYTES + 20] ^= 0xFF
    (journal_of(path) / name).write_bytes(data)
    for repair in (False, True):
        with pytest.raises(RuntimeError) as refused:
            VectorDatabase().load(str(path), repair=repair)
        words = str(refused.value)
        assert "holds record 7 at byte 128, which does not read" in words, words
        assert words.endswith(
            "Put back the directory that the journal follows, or open this one as of its last "
            "save with load(checkpoint_only=True)."
        ), words
        assert segments(path) == {name: bytes(data)}
    assert len(VectorDatabase().load(str(path), checkpoint_only=True)) == 2
    assert segments(path) == {name: bytes(data)}
    shutil.rmtree(path)
    (tmp_path / "later.zdb").rename(path)
    with pytest.warns(RuntimeWarning, match="was damaged at byte 128 of"):
        assert len(VectorDatabase().load(str(path), repair=True)) == 4


@pytest.mark.parametrize("kind", ["segments", "one file"])
def test_a_journal_beside_a_directory_saved_without_one_gives_a_warning(tmp_path, kind):
    """A directory that save() wrote opens as that save left it where a journal
    sits beside it. load() gives a RuntimeWarning that names the journal,
    which stays as it was, and load(checkpoint_only=True) gives none."""
    path = tmp_path / "plain.zdb"
    build(2).save(str(path))
    if kind == "segments":
        other = tmp_path / "other.zdb"
        index = build(2)
        index.journal_to(str(other))
        add(index, 2, 4)
        del index
        gc.collect()
        beside = journal_of(other).rename(journal_of(path))
    else:
        beside = path.with_name(path.name + ".zdbwal")
        beside.write_bytes(b"a journal")
    before = {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message).split(". ")[0] for w in warned] == [
        f"The directory {path} was saved without a journal, and a journal sits beside it at "
        f"{beside}"]
    assert len(loaded) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path), checkpoint_only=True)) == 2
    assert {p: p.read_bytes() for p in sorted(tmp_path.rglob("*")) if p.is_file()} == before


# ------------------------------------------------------------
# The line a warning of load() names
# ------------------------------------------------------------
@pytest.mark.parametrize("state", ["no segment", "a damaged record", "a read_only feature"])
def test_a_warning_of_load_names_the_line_that_called_it(tmp_path, state):
    """A RuntimeWarning of load() names the file and the line of the call, for
    a journal that holds no segment, for a repair and for an index that opens
    read only."""
    path = tmp_path / "warned.zdb"
    if state == "no segment":
        without_its_segments(path, 0)
        date_manifest(path, 3600)
    else:
        index = build()
        index.journal_to(str(path))
        for call in range(3):
            add(index, 2 * call, 2 * call + 2)
        del index
        gc.collect()
    if state == "a damaged record":
        [(name, held)] = segments(path).items()
        damaged = bytearray(held)
        damaged[SEGMENT_HEADER_BYTES + 40] ^= 0x40
        (journal_of(path) / name).write_bytes(damaged)
    elif state == "a read_only feature":
        listed = manifest(path)
        listed["features"]["probe"] = "read_only"
        (path / "manifest.json").write_text(json.dumps(listed), encoding="utf-8", newline="\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        VectorDatabase().load(str(path), repair=state == "a damaged record")
    assert [(w.category, w.filename, w.lineno) for w in caught] == [(RuntimeWarning, __file__, line)]


# ------------------------------------------------------------
# The three durabilities
# ------------------------------------------------------------
@pytest.mark.parametrize("durability, interval_ms, expected", [
    ("call", None, {"journal_durability": "call"}),
    ("interval", None, {"journal_durability": "interval", "journal_interval_ms": "10"}),
    ("interval", 25, {"journal_durability": "interval", "journal_interval_ms": "25"}),
    ("none", None, {"journal_durability": "none"}),
])
def test_journal_to_takes_one_of_three_durabilities(tmp_path, durability, interval_ms, expected):
    index = build(2)
    path = tmp_path / f"{durability}.zdb"
    kwargs = {"durability": durability}
    if interval_ms is not None:
        kwargs["interval_ms"] = interval_ms
    index.journal_to(str(path), **kwargs)
    keys = journal_keys(index)
    for key, value in expected.items():
        assert keys[key] == value
    assert ("journal_interval_ms" in keys) == (durability == "interval")
    assert f"journal={durability}" in index.info()
    add(index, 2, 12)
    del index
    gc.collect()
    # Whatever the policy, a process that stops loses nothing a call
    # returned from.
    loaded = VectorDatabase().load(str(path), **kwargs)
    assert len(loaded) == 12
    for key, value in expected.items():
        assert journal_keys(loaded)[key] == value


def test_journal_to_refuses_what_is_not_a_durability(tmp_path):
    index = build(1)
    path = str(tmp_path / "refused.zdb")
    with pytest.raises(ValueError, match="durability must be 'call', 'interval' or 'none', got 'sync'"):
        index.journal_to(path, durability="sync")
    with pytest.raises(TypeError):
        index.journal_to(path, durability=3)
    with pytest.raises(ValueError, match="interval_ms applies to durability='interval' alone"):
        index.journal_to(path, durability="call", interval_ms=5)
    with pytest.raises(ValueError, match="interval_ms applies to durability='interval' alone"):
        index.journal_to(path, durability="none", interval_ms=5)
    with pytest.raises(ValueError, match="at least 1"):
        index.journal_to(path, durability="interval", interval_ms=0)
    with pytest.raises(ValueError, match="^interval_ms cannot be negative, got -1$"):
        index.journal_to(path, durability="interval", interval_ms=-1)
    with pytest.raises(TypeError):
        index.journal_to(path, durability="interval", interval_ms=2.5)
    # Nothing was written by any refusal.
    assert list(tmp_path.iterdir()) == []
    assert index.journal_path is None


# ------------------------------------------------------------
# load's three arguments
# ------------------------------------------------------------
def test_load_takes_a_durability_only_where_there_is_a_journal(tmp_path):
    index = build(3)
    journaled = tmp_path / "journaled.zdb"
    index.journal_to(str(journaled))
    del index
    gc.collect()
    plain = build(3)
    unjournaled = tmp_path / "plain.zdb"
    plain.save(str(unjournaled))

    loaded = VectorDatabase().load(str(journaled), durability="none")
    assert journal_keys(loaded)["journal_durability"] == "none"
    del loaded
    gc.collect()
    loaded = VectorDatabase().load(str(journaled), durability="interval", interval_ms=50)
    assert journal_keys(loaded)["journal_interval_ms"] == "50"
    del loaded
    gc.collect()

    with pytest.raises(ValueError, match="has no journal"):
        VectorDatabase().load(str(unjournaled), durability="call")
    with pytest.raises(ValueError, match="interval_ms applies to durability='interval' alone"):
        VectorDatabase().load(str(unjournaled), interval_ms=5)
    with pytest.raises(ValueError, match="durability must be"):
        VectorDatabase().load(str(journaled), durability="fsync")
    with pytest.raises(ValueError, match="checkpoint_only"):
        VectorDatabase().load(str(journaled), checkpoint_only=True, durability="none")
    with pytest.raises(ValueError, match="checkpoint_only"):
        VectorDatabase().load(str(journaled), checkpoint_only=True, interval_ms=5)
    # A refusal after the directory was read left it as it was.
    assert len(VectorDatabase().load(str(unjournaled))) == 3


def test_checkpoint_only_opens_the_checkpoint_and_leaves_the_journal_alone(tmp_path):
    index = build(2)
    path = tmp_path / "ckpt.zdb"
    journal = journal_of(path)
    index.journal_to(str(path))
    add(index, 2, 5)
    del index
    gc.collect()

    loaded = VectorDatabase().load(str(path), checkpoint_only=True)
    assert len(loaded) == 2, "the three records in the journal were not applied"
    assert loaded.journal_path is None
    assert journal_keys(loaded) == {}
    # The journal was not opened, so it can go while the index is alive,
    # and the index records nothing until a journal is opened on it.
    shutil.rmtree(journal)
    add(loaded, 10, 12)
    assert len(loaded) == 4
    # A directory whose journal is gone refuses to open the ordinary way,
    # and still opens as the checkpoint, which the refusal says.
    with pytest.raises(FileNotFoundError) as refused:
        VectorDatabase().load(str(path))
    assert str(refused.value).endswith(
        "or open the directory as of its last save with load(checkpoint_only=True).")
    assert len(VectorDatabase().load(str(path), checkpoint_only=True)) == 2
    # And it can be journaled afresh, which writes a checkpoint of what it
    # now holds.
    loaded.journal_to(str(path))
    assert journal.is_dir()
    assert manifest(path)["journal"]["sequence"] == 0
    del loaded
    gc.collect()
    assert len(VectorDatabase().load(str(path))) == 4


RECOVERY_KEYS = [
    "checkpoint_sequence", "checkpoint_taken", "damage", "first_sequence", "format_version",
    "graph_rebuilt", "journaled", "read_only", "read_only_reason", "records_in_journal",
    "repair", "replaced", "replayed", "restored_from_aside", "segments", "skipped",
    "upgraded_from", "withdrawn",
]


def test_recovery_is_none_on_an_index_created_here():
    assert build(3).recovery is None


def test_recovery_says_what_a_load_did(tmp_path):
    """A directory with no journal, a journaled one replayed, and one opened
    as the checkpoint alone, each reported as the load found it."""
    plain = tmp_path / "plain.zdb"
    build(3).save(str(plain))
    recovery = VectorDatabase().load(str(plain)).recovery
    assert sorted(recovery) == RECOVERY_KEYS
    assert recovery["format_version"] == "5.0.0"
    assert recovery["journaled"] is False
    assert recovery["replayed"] == 0
    assert recovery["first_sequence"] == 0
    assert recovery["damage"] is None
    assert recovery["read_only"] is False
    assert recovery["read_only_reason"] is None
    assert recovery["checkpoint_taken"] is None
    assert recovery["repair"] is None

    index = build(2)
    path = tmp_path / "j.zdb"
    index.journal_to(str(path))
    add(index, 2, 6)
    add(index, 6, 8)
    del index
    gc.collect()
    loaded = VectorDatabase().load(str(path))
    recovery = loaded.recovery
    assert recovery["journaled"] is True
    assert recovery["checkpoint_sequence"] == 0
    assert recovery["first_sequence"] == 1
    assert recovery["records_in_journal"] == 6
    assert recovery["replayed"] == 6
    assert recovery["withdrawn"] == 0
    assert recovery["skipped"] == 0
    assert recovery["segments"] == 1
    assert recovery["restored_from_aside"] is False
    assert recovery["graph_rebuilt"] is False
    assert recovery["upgraded_from"] is None
    assert loaded.recovery == recovery, "the report stays with the index"
    del loaded
    gc.collect()

    alone = VectorDatabase().load(str(path), checkpoint_only=True).recovery
    assert alone["journaled"] is False
    assert alone["checkpoint_sequence"] == 0
    assert alone["replayed"] == 0


def test_the_journal_closes_when_the_index_is_dropped(tmp_path):
    """load holds the journal open; dropping the index lets it go."""
    index = build(2)
    path = tmp_path / "held.zdb"
    journal = journal_of(path)
    index.journal_to(str(path))
    del index
    gc.collect()
    loaded = VectorDatabase().load(str(path))
    assert loaded.journal_path == str(journal)
    del loaded
    gc.collect()
    shutil.rmtree(journal)
    with pytest.raises(FileNotFoundError):
        VectorDatabase().load(str(path))


# ------------------------------------------------------------
# A text layer with an external tokenizer
# ------------------------------------------------------------
def whitespace(text):
    """A tokenizer of the caller's own: whitespace, case kept."""
    return text.split()


def test_an_external_tokenizer_is_handed_to_load_and_the_replayed_records_are_found(tmp_path):
    index = VectorDatabase().create(
        "hnsw", dim=DIM, space="l2", expected_size=100,
        sparse={"name": "text", "tokenizer": whitespace},
    )
    path = tmp_path / "external.zdb"
    index.journal_to(str(path))
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((2, DIM)).astype(np.float32)
    # Past the checkpoint, so the records and their terms live in the
    # journal alone.
    result = index.add([{"id": "a", "vector": vectors[0], "text": "Alpha beta"},
                        {"id": "b", "vector": vectors[1], "text": "beta GAMMA"}])
    assert result.is_success(), result.errors
    before = index.query(arms=[{"text": "GAMMA"}], top_k=5)
    assert [hit["id"] for hit in before] == ["b"]
    del index
    gc.collect()

    with pytest.raises(RuntimeError, match="tokenizer of the caller's own"):
        VectorDatabase().load(str(path))
    with pytest.raises(RuntimeError, match="declares itself simple"):
        VectorDatabase().load(str(path), tokenizer="simple")

    loaded = VectorDatabase().load(str(path), tokenizer=whitespace)
    assert journal_keys(loaded)["journal_records"] == "5", "two inserts and three interned terms"
    assert loaded.query(arms=[{"text": "GAMMA"}], top_k=5) == before
    assert loaded.query(arms=[{"text": "gamma"}], top_k=5) == [], "the caller's tokenizer keeps case"
    assert loaded.get_stats()["sparse_tokenizer"] == "external"
    result = loaded.add({"id": "c", "vector": vectors[0], "text": "GAMMA delta"})
    assert result.is_success(), result.errors
    assert sorted(hit["id"] for hit in loaded.query(arms=[{"text": "GAMMA"}], top_k=5)) == ["b", "c"]


# ------------------------------------------------------------
# What a journaled index refuses that an unjournaled one accepts
# ------------------------------------------------------------
def test_the_journal_ceiling_applies_to_a_journaled_index_alone(tmp_path):
    """A record whose journal entry would exceed 65 MiB is refused by a
    journaled index and accepted by one without a journal."""
    big = {"ids": ["big"], "embeddings": [[0.5] * DIM],
           "metadatas": [{"blob": "x" * (65 * 1024 * 1024)}]}
    plain = build()
    assert plain.add(big).is_success()
    assert len(plain) == 1

    journaled = build()
    journaled.journal_to(str(tmp_path / "ceiling.zdb"))
    result = journaled.add(big)
    assert result.total_errors == 1 and result.total_inserted == 0
    assert result.errors[0].startswith("Vector big: ValueError:"), result.errors
    assert len(journaled) == 0
    # The refusal moved nothing: the next record takes the first id.
    add(journaled, 0, 1)
    assert len(journaled) == 1
    assert journal_keys(journaled)["journal_records"] == "1"


def test_a_metadata_change_past_the_journal_ceiling_is_refused_and_changes_nothing(tmp_path):
    """update_metadata() and add_metadata() raise ValueError on a journaled
    index where the journal entry would exceed 65 MiB, and change nothing. A
    shorter change goes in after them, and the next load holds that one."""
    path = str(tmp_path / "ceiling.zdb")
    index = build(1)
    index.journal_to(path)
    blob = {"blob": "x" * (65 * 1024 * 1024)}
    # What an entry holds beside the text: 8 bytes, the ID "r0" and the JSON
    # {"blob":""} for a record, and 12 bytes and the key for the index.
    for name, arguments, around in [("update_metadata", ("r0", blob), 21),
                                    ("add_metadata", (blob,), 16)]:
        with pytest.raises(ValueError) as refused:
            getattr(index, name)(*arguments)
        assert str(refused.value) == (
            f"The metadata encodes to {65 * 1024 * 1024 + around} bytes and the journal's record "
            f"ceiling is 68157440 bytes. Nothing was changed. Reduce the metadata.")
    record, = index.get_records(["r0"], return_vector=False)
    assert record["metadata"] == {"i": 0}
    assert index.get_all_metadata() == {}
    assert journal_keys(index)["journal_records"] == "0"

    assert index.update_metadata("r0", {"blob": "y"})
    index.add_metadata({"blob": "z"})
    del index
    gc.collect()
    loaded = VectorDatabase().load(path)
    record, = loaded.get_records(["r0"], return_vector=False)
    assert record["metadata"] == {"blob": "y"}
    assert loaded.get_all_metadata() == {"blob": "z"}


# ------------------------------------------------------------
# The last internal id
# ------------------------------------------------------------
LAST_INTERNAL_ID = 4_294_967_294


@pytest.mark.parametrize("journaled", [False, True], ids=["unjournaled", "journaled"])
def test_an_index_at_its_last_internal_id_refuses_an_add_and_still_opens(tmp_path, journaled):
    """An index that has issued its last internal id refuses the next record,
    an overwrite of a held one included, and what it holds stays searchable,
    removable, savable and loadable. clear() starts the ids again.

    The counter is set in config.json, which is where a long life of
    overwrites and compactions leaves it."""
    saved = tmp_path / "saved.zdb"
    index = build(3)
    index.save(str(saved))
    del index
    gc.collect()
    config = json.loads((saved / "config.json").read_text(encoding="utf-8"))
    config["id_counter"] = LAST_INTERNAL_ID
    (saved / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    repair_manifest(saved, "config.json")

    index = VectorDatabase().load(str(saved))
    path = saved
    if journaled:
        path = tmp_path / "journaled.zdb"
        index.journal_to(str(path))
    journal = segments(path) if journaled else None

    record = {"ids": ["r3"], "embeddings": [[0.5] * DIM], "metadatas": [{"i": 3}]}
    result = index.add(record)
    assert result.total_inserted == 0 and result.total_errors == 1
    assert result.errors[0].startswith(
        "Vector r3: RuntimeError: This collection has issued its last internal id, "
        "4294967294."), result.errors
    assert "clear()" in result.errors[0]
    replacement = {"ids": ["r0"], "embeddings": [[0.25] * DIM], "metadatas": [{"i": 99}]}
    result = index.add(replacement)
    assert result.total_errors == 1 and "last internal id" in result.errors[0]
    assert index.get_records(["r0"], return_vector=False)[0]["metadata"] == {"i": 0}
    if journaled:
        assert segments(path) == journal, "nothing reached the journal"

    assert len(index.search([0.5] * DIM, top_k=3)) == 3
    assert index.update_metadata("r2", {"i": 20})
    assert index.remove_point("r1")
    index.save(str(path))
    del index
    gc.collect()

    reopened = VectorDatabase().load(str(path))
    assert sorted(reopened.list(number=10)) == [("r0", {"i": 0}), ("r2", {"i": 20})]
    assert reopened.add(record).total_errors == 1
    assert reopened.clear() == 2
    add(reopened, 10, 12)
    reopened.save(str(path))
    del reopened
    gc.collect()
    again = VectorDatabase().load(str(path))
    assert sorted(id for id, _ in again.list(number=10)) == ["r10", "r11"]


# ------------------------------------------------------------
# A generated id after a replay
# ------------------------------------------------------------
def test_a_generated_id_a_replay_restores_is_not_generated_again(tmp_path):
    """The records a load replays hold the ids generated before the process
    let the index go, so the next generated id follows them, and no replayed
    record is replaced."""
    index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=50)
    path = tmp_path / "generated.zdb"
    index.journal_to(str(path))
    added = index.add({"vectors": [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]})
    assert added.ids == ["vec_1", "vec_2", "vec_3"]
    del index
    gc.collect()

    loaded = VectorDatabase().load(str(path))
    held = loaded.get_records(["vec_1", "vec_2", "vec_3"], return_vector=True)
    assert loaded.add({"vectors": [[0, 0, 0, 1.0]]}).ids == ["vec_4"]
    assert len(loaded) == 4
    assert loaded.get_records(["vec_1", "vec_2", "vec_3"], return_vector=True) == held


def test_a_removed_or_cleared_generated_id_is_not_generated_again_after_a_replay(tmp_path):
    """A record the journal inserted and then removed, or that a clear
    dropped, held its generated id, so a replay does not issue it again."""
    index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=50)
    path = tmp_path / "removed.zdb"
    index.journal_to(str(path))
    assert index.add({"vectors": [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]}).ids == ["vec_1", "vec_2"]
    assert index.remove_point("vec_2")
    assert index.add({"vectors": [[0, 0, 1.0, 0]]}).ids == ["vec_3"]
    index.clear()
    del index
    gc.collect()

    loaded = VectorDatabase().load(str(path))
    assert len(loaded) == 0
    assert loaded.add({"vectors": [[0, 0, 0, 1.0]]}).ids == ["vec_4"]


# ------------------------------------------------------------
# A text record refused once its terms are counted
# ------------------------------------------------------------
def test_a_text_record_refused_after_its_terms_are_counted_is_recovered_whole(tmp_path):
    """A text record whose journal entry passes the ceiling is refused once
    its terms are counted, and its call admits nothing. The call still
    commits the terms the dictionary kept, so the index that recovers the
    directory holds the dictionary the live index held, and the recovery
    finds no damage after the index was let go."""
    index = VectorDatabase().create("hnsw", dim=4, expected_size=50,
                                    sparse={"tokenizer": "simple"})
    path = tmp_path / "text.zdb"
    index.journal_to(str(path))
    assert index.add({"ids": ["a"], "embeddings": [[0.1, 0.2, 0.3, 0.4]],
                      "texts": ["alpha bravo"]}).is_success()
    refused = index.add({"ids": ["b"], "embeddings": [[0.2, 0.1, 0.3, 0.4]],
                         "texts": ["charlie delta"],
                         "metadatas": [{"blob": "x" * (66 << 20)}]})
    assert refused.total_errors == 1 and "b" not in index, refused.errors
    live_terms = index.get_stats()["term_count"]
    assert live_terms == "4"
    del index
    gc.collect()

    loaded = VectorDatabase().load(str(path))
    assert loaded.recovery["damage"] is None, loaded.recovery["damage"]
    assert loaded.get_stats()["term_count"] == live_terms
    assert len(loaded) == 1


# ------------------------------------------------------------
# Metadata as deep as add() takes comes back after a replay
# ------------------------------------------------------------
def lists(levels, innermost=None):
    """`levels` lists, one inside the next, the innermost holding
    `innermost`, or nothing where it is None."""
    value = [] if innermost is None else [innermost]
    for _ in range(levels - 1):
        value = [value]
    return value


@pytest.mark.parametrize("levels, innermost", [(126, 1), (127, None)],
                         ids=["126-around-an-int", "127-empty"])
def test_deep_metadata_comes_back_after_a_replay_and_its_checkpoint(tmp_path, levels, innermost):
    """A field that reaches level 128, the deepest add() and update_metadata()
    take, is journaled by both, comes back after a replay, and comes back
    again after the checkpoint the replayed index writes and a load of it."""
    value = lists(levels, innermost)
    path = tmp_path / "deep.zdb"
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    index.journal_to(str(path))
    assert index.add({"id": "k", "values": [1.0, 0.5], "metadata": {"k": value}}).is_success()
    assert index.add({"id": "u", "values": [0.5, 1.0], "metadata": {"k": 1}}).is_success()
    assert index.update_metadata("u", {"k": value})
    del index
    gc.collect()

    replayed = VectorDatabase().load(str(path))
    for record in replayed.get_records(["k", "u"], return_vector=False):
        assert record["metadata"] == {"k": value}, record["id"]
    replayed.checkpoint()
    del replayed
    gc.collect()
    loaded = VectorDatabase().load(str(path))
    for record in loaded.get_records(["k", "u"], return_vector=False):
        assert record["metadata"] == {"k": value}, record["id"]


def kept_under(entry):
    """The metadata a record whose entry `entry` is not a dict comes back
    with."""
    return {"text": entry} if isinstance(entry, str) else {"value": entry}


@pytest.mark.parametrize("levels, innermost", [(126, 1), (127, None)],
                         ids=["a-scalar-at-level-128", "a-list-at-level-128"])
def test_every_entry_add_takes_comes_back_after_a_replay_and_its_checkpoint(tmp_path, levels,
                                                                            innermost):
    """Every metadata entry add() takes is journaled, comes back after a
    replay, and comes back again after a checkpoint of the replayed index and
    a load of it: a str, an int, and a list at level 128 and one a level
    deeper, each where add() takes it."""
    entries = {"s": "a str", "i": 7, "at": lists(levels, innermost),
               "past": lists(levels + 1, innermost)}
    path = tmp_path / "entries.zdb"
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    index.journal_to(str(path))
    taken = {}
    for record_id, entry in entries.items():
        if index.add({"id": record_id, "values": [0.1, 0.2], "metadata": entry}).is_success():
            taken[record_id] = entry
    assert {"s", "i", "at"} <= set(taken), sorted(taken)
    del index
    gc.collect()

    replayed = VectorDatabase().load(str(path))
    assert len(replayed) == len(taken)
    for record_id, entry in taken.items():
        assert replayed.get_records(record_id)[0]["metadata"] == kept_under(entry), record_id
    replayed.checkpoint()
    del replayed
    gc.collect()
    loaded = VectorDatabase().load(str(path))
    assert len(loaded) == len(taken)
    for record_id, entry in taken.items():
        assert loaded.get_records(record_id)[0]["metadata"] == kept_under(entry), record_id


# ------------------------------------------------------------
# journal_bytes counts a segment a checkpoint cannot delete
# ------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="an open file stops its deletion on Windows alone")
def test_journal_bytes_counts_a_segment_a_checkpoint_cannot_delete(tmp_path):
    """A segment a checkpoint cannot delete, being one another handle holds
    open without leave to delete it, stays in the journal, is counted in
    journal_segments, and adds its length to journal_bytes, which is the
    length of every segment together. The journal's Rust tests hold the same
    on every system."""
    path = tmp_path / "kept.zdb"
    index = build(20)
    index.journal_to(str(path))
    add(index, 20, 40)
    [segment] = sorted(journal_of(path).glob("*.zdbseg"))
    with open(segment, "rb"):
        index.checkpoint()
        stats = index.get_stats()
        held = sorted(journal_of(path).glob("*.zdbseg"))
        lengths = sum(each.stat().st_size for each in held)
    assert len(held) == 2, held
    assert stats["journal_segments"] == "2", stats["journal_segments"]
    assert int(stats["journal_bytes"]) == lengths, (stats["journal_bytes"], lengths)


# ------------------------------------------------------------
# A save whose journal cannot create its next segment
# ------------------------------------------------------------
@pytest.mark.parametrize("call", ["journal_to", "checkpoint", "save"])
def test_a_save_whose_journal_cannot_create_a_segment_says_to_call_checkpoint(tmp_path, call):
    """Where journal_to(), checkpoint() or save() has saved the index and the journal
    then cannot create its next segment, here since a folder has that segment's name,
    the call raises RuntimeError. The error names the segment, the directory that holds
    the index, and checkpoint(). The index refuses each change until then. Once the
    folder is gone, checkpoint() succeeds, and a load holds the next change."""
    path = tmp_path / "docs.zdb"
    index = build()
    if call != "journal_to":
        index.journal_to(str(path))
    add(index, 0, 3)
    folder = journal_of(path) / f"{1 if call == 'journal_to' else 5:020}.zdbseg"
    folder.mkdir(parents=True)
    arguments = () if call == "checkpoint" else (str(path),)
    with pytest.raises(RuntimeError) as raised:
        getattr(index, call)(*arguments)
    words = str(raised.value)
    assert words.startswith(f"Failed to create the journal {folder}: "), words
    assert words.endswith(
        f"). The index is saved in {path} and has a journal. Call checkpoint() before the next "
        "change."
    ), words
    assert index.journal_path == str(journal_of(path))
    folder.rmdir()
    late = {"ids": ["late"], "embeddings": np.ones((1, DIM), dtype=np.float32)}
    assert index.add(late).total_errors == 1
    index.checkpoint()
    assert index.add(late).is_success()
    del index
    gc.collect()
    loaded = VectorDatabase().load(str(path))
    assert len(loaded) == 4 and "late" in loaded


# ------------------------------------------------------------
# A checkpoint with no change writes over the empty segment
# ------------------------------------------------------------
def test_a_checkpoint_with_no_change_goes_on_while_another_handle_reads_the_segment(tmp_path):
    """A checkpoint with no change since the last one writes over the empty
    segment that one left, and removes and creates none. So a handle that
    another program holds open on that segment to read it stops neither the
    checkpoint nor a load, and the index goes on taking changes and keeps
    them."""
    path = tmp_path / "read.zdb"
    index = build(20)
    index.journal_to(str(path))
    add(index, 20, 40)
    index.checkpoint()
    [segment] = sorted(journal_of(path).glob("*.zdbseg"))
    assert segment.stat().st_size == SEGMENT_HEADER_BYTES
    with open(segment, "rb"):
        index.checkpoint()
        stats = index.get_stats()
        assert stats["journal_segments"] == "1", stats["journal_segments"]
        assert stats["journal_bytes"] == str(SEGMENT_HEADER_BYTES), stats["journal_bytes"]
        add(index, 40, 50)
        del index
        gc.collect()
        loaded = VectorDatabase().load(str(path))
        assert len(loaded) == 50
        add(loaded, 50, 60)
    del loaded
    gc.collect()
    assert len(VectorDatabase().load(str(path))) == 60


# ------------------------------------------------------------
# A journal_to() that fails before its directory is in place
# ------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="an open file stops its deletion on Windows alone")
def test_a_journal_to_whose_save_fails_before_its_directory_is_in_place_journals_nothing(tmp_path):
    """A journal_to() whose save fails before its directory is in place, here
    at a staging directory an interrupted save left that another handle holds
    a file open in, raises and leaves the index as it was: no journal, every
    change taken, the lock let go and the journal's directory it created
    removed. Once the handle is closed, journal_to() journals it. The
    engine's Rust tests hold the same on every system."""
    path = tmp_path / "undone.zdb"
    index = build(20)
    staging = tmp_path / "undone.zdb.zdbtmp"
    staging.mkdir()
    held = staging / "held.bin"
    held.write_bytes(b"x")
    with open(held, "rb"):
        with pytest.raises(RuntimeError, match="a staging directory an interrupted save left"):
            index.journal_to(str(path))
        assert index.journal_path is None
        assert not journal_of(path).exists()
        add(index, 20, 30)
    index.journal_to(str(path))
    add(index, 30, 40)
    del index
    gc.collect()
    assert len(VectorDatabase().load(str(path))) == 40


@contextlib.contextmanager
def shared_for_reading(path):
    """A handle on `path` that lets others read it and nothing more, as a
    backup tool or a scanner may hold a file, held for the block."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    generic_read, share_read, open_existing = 0x80000000, 0x1, 3
    handle = kernel.CreateFileW(str(path), generic_read, share_read, None, open_existing, 0, None)
    assert handle not in (None, wintypes.HANDLE(-1).value), ctypes.get_last_error()
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="a handle that denies others writing is Windows' alone")
@pytest.mark.parametrize("appended", [0, 3], ids=["empty", "holding-records"])
def test_a_load_while_another_handle_shares_reading_alone_on_the_active_segment_opens(tmp_path,
                                                                                     appended):
    """A load of a journaled directory while another handle holds its active
    segment, letting others read it and nothing more, opens with every
    record. The segment stays as it is, counted in journal_segments, and the
    journal takes nothing until a checkpoint moves past it. With no record
    after the last checkpoint, a checkpoint while the handle is held raises,
    since the segment it rolls onto takes the held one's name; with records,
    it moves past the segment while the handle is held. Neither loses a
    record, as a load while the handle is still held shows, and the first
    checkpoint after the handle closes takes changes and keeps them. A held
    segment with records stays whole until the next load moves it into the
    quarantine. The journal's Rust tests hold the same on every system, and
    hold that such a checkpoint holds every record before it writes over or
    removes a segment."""
    path = tmp_path / "shared.zdb"
    index = build(10)
    index.journal_to(str(path))
    add(index, 10, 20)
    index.checkpoint()
    if appended:
        add(index, 20, 20 + appended)
    del index
    gc.collect()
    [segment] = sorted(journal_of(path).glob("*.zdbseg"))
    before = segment.read_bytes()
    held = 20 + appended
    with shared_for_reading(segment):
        loaded = VectorDatabase().load(str(path))
        assert len(loaded) == held
        assert loaded.get_stats()["journal_segments"] == "1"
        refused = loaded.add({"ids": ["late"], "embeddings": np.zeros((1, DIM), dtype=np.float32)})
        assert refused.total_errors == 1, refused.errors
        assert "could not be opened for writing" in refused.errors[0], refused.errors
        if appended:
            loaded.checkpoint()
            add(loaded, 100, 102)
            held += 2
        else:
            with pytest.raises(RuntimeError, match="could not give way"):
                loaded.checkpoint()
        assert segment.read_bytes() == before
        del loaded
        gc.collect()
        loaded = VectorDatabase().load(str(path))
        assert len(loaded) == held
    loaded.checkpoint()
    assert loaded.get_stats()["journal_segments"] == ("2" if appended else "1")
    assert (segment.read_bytes() == before) == bool(appended)
    add(loaded, 200, 202)
    del loaded
    gc.collect()
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        assert len(VectorDatabase().load(str(path))) == held + 2
    told = ["held segment files of another save" in str(w.message) for w in warned]
    assert told == ([True] if appended else [])
    assert len(segments(path)) == 1
    moved = [p.read_bytes() for p in journal_of(path).glob("quarantine/*/*")]
    assert moved == ([before] if appended else [])
