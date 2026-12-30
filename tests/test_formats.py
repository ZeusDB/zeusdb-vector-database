"""Saved directories at earlier formats, and the format this build writes.

Three of the fixtures under tests/fixtures/formats are journaled directories:
a raw index at 3.0.0, one trained with scalar quantization at 3.1.0, and one
with a text space at 4.0.0. Each holds records above its checkpoint in a
journal of format version 1 that ends in a torn tail, and an expected.json
naming every record a recovery must hold, with its vector as the hexadecimal
of its float32 bytes. A load replays the journal and writes the directory
again at 5.0.0, so every test loads a copy.

Fifteen more are unjournaled directories, one at each of five earlier
formats and one at 4.0.0 for each graph kind: a raw index at 1.0.0, whose
two-file dump no build reads, product and scalar quantized ones at 1.1.0 and
1.2.0, text spaces at 2.0.0 and 2.1.0, and the four raw spaces, product
quantized cosine and l2 and the four scalar spaces at 4.0.0. Each holds
`index.zdb` and an expected.json recording its records, every one of them for
a fixture of up to 120 records and a digest of them with one in fifty in full
for a fixture of 1,000. A load reads each version 1 dump rather than
rebuilding it, and a save writes the directory at 5.0.0, each row in its dump
once.

A 5.0.0 manifest also keeps the fields every release from 0.5.0 to 0.13.0
parses before its version check, so those releases refuse the directory with
their version message rather than a parse error.
"""

import gc
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest
from helpers import checksum, reframe, repair_manifest, reseal_dump, unframe
from zeusdb_vector_database import VectorDatabase

FIXTURES = Path(__file__).parent / "fixtures" / "formats"
NAMES = ["v3.0.0-journaled", "v3.1.0-journaled-int8", "v4.0.0-journaled-text"]


def copy_of(name, tmp_path):
    """A copy of the fixture `name`, and the directory in it to load."""
    target = tmp_path / name
    shutil.copytree(FIXTURES / name, target)
    return target / "journaled.zdb"


def expected_of(name):
    return json.loads((FIXTURES / name / "expected.json").read_text(encoding="utf-8"))


def manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def holds(index, expected):
    """Every recorded record held with its vector bit for bit and its
    metadata, nothing absent held, nothing else held, and the term count."""
    records = expected["records"]
    names = sorted(records, key=lambda name: int(name[1:]))
    held = index.get_records(names, return_vector=True)
    assert len(held) == len(names)
    for record in held:
        want = records[record["id"]]
        assert np.asarray(record["vector"], dtype="<f4").tobytes().hex() == want["vector"], record["id"]
        assert record["metadata"] == want["metadata"], record["id"]
    for absent in expected["absent"]:
        assert absent not in index
    assert len(index) == len(names)
    stats = index.get_stats()
    if expected["term_count"] is None:
        assert "term_count" not in stats
    else:
        assert int(stats["term_count"]) == expected["term_count"]


@pytest.mark.parametrize("name", NAMES)
def test_every_fixture_upgrades_with_every_record_it_recorded(tmp_path, name):
    """The load replays the file at journal format version 1, writes the
    directory again at 5.0.0 with a journal of segments carrying the sequence
    on, and deletes the file. A second load replays nothing and holds the
    same, and a record added after the upgrade survives a third."""
    path = copy_of(name, tmp_path)
    expected = expected_of(name)
    version_1_journal = path.parent / "journaled.zdb.zdbwal"
    journal = path.parent / "journaled.zdb.zdbjournal"
    assert version_1_journal.is_file() and not journal.exists()

    index = VectorDatabase().load(str(path))
    holds(index, expected)
    m = manifest(path)
    assert m["format_version"] == "5.0.0"
    assert m["journal"]["file"] == "journaled.zdb.zdbjournal"
    reached = expected["torn_sequence"] - 1
    assert m["journal"]["sequence"] == reached
    assert m["identity"]["sequence"] == reached
    assert not version_1_journal.exists(), "the file at journal format version 1 went"
    assert [p.name for p in journal.iterdir()] == [f"{reached + 1:020d}.zdbseg"]
    assert index.get_stats()["journal_records"] == "0"
    del index
    gc.collect()

    again = VectorDatabase().load(str(path))
    holds(again, expected)
    rng = np.random.default_rng(835)
    added = again.add({"ids": ["after"], "embeddings": rng.standard_normal((1, expected["dim"])).astype(np.float32)})
    assert added.is_success(), added.errors
    del again
    gc.collect()
    third = VectorDatabase().load(str(path))
    assert "after" in third
    assert len(third) == len(expected["records"]) + 1


@pytest.mark.parametrize("name", NAMES)
def test_a_fixtures_checkpoint_alone_upgrades_nothing(tmp_path, name):
    """checkpoint_only=True opens the directory as it stood at its last save
    and changes no file of it or its journal."""
    path = copy_of(name, tmp_path)
    folder = path.parent

    def files():
        return sorted((p.relative_to(folder).as_posix(), p.read_bytes())
                      for p in folder.rglob("*") if p.is_file() and p.suffix != ".zdblock")

    before = files()
    index = VectorDatabase().load(str(path), checkpoint_only=True)
    assert len(index) == expected_of(name)["checkpoint_records"]
    del index
    gc.collect()
    assert files() == before


@pytest.mark.parametrize("repair", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_an_earlier_directory_beside_the_journal_of_its_upgrade_is_refused(tmp_path, name, repair):
    """A directory below 5.0.0, put back beside the journal that its upgrade
    started, raises RuntimeError with repair=True and without it, and nothing
    changes. Once that journal is moved away, load() upgrades the directory
    again."""
    path = copy_of(name, tmp_path)
    expected = expected_of(name)
    upgraded = VectorDatabase().load(str(path))
    added = upgraded.add({"ids": ["after"],
                          "embeddings": np.zeros((1, expected["dim"]), dtype=np.float32) + 0.5})
    assert added.is_success(), added.errors
    del upgraded
    gc.collect()
    shutil.rmtree(path)
    earlier = copy_of(name, tmp_path / "earlier")
    earlier.rename(path)
    earlier.with_name("journaled.zdb.zdbwal").rename(path.with_name("journaled.zdb.zdbwal"))
    journal = path.with_name("journaled.zdb.zdbjournal")
    before = files_of(path.parent)
    with pytest.raises(RuntimeError) as refused:
        VectorDatabase().load(str(path), repair=repair)
    assert str(refused.value).startswith(
        f"The directory {path} is at format {expected['format_version']}, and the journal beside "
        f"it at {journal} belongs to another directory that was at that path.")
    assert files_of(path.parent) == before
    journal.rename(tmp_path / "moved.zdbjournal")
    holds(VectorDatabase().load(str(path)), expected)


@pytest.mark.parametrize("repair", [False, True])
def test_an_earlier_directory_that_opens_read_only_names_the_journal_of_its_upgrade(
        tmp_path, repair):
    """A directory below 5.0.0, beside the journal that its upgrade started and
    with a lock file that this process cannot write, opens read only with
    repair=True and without it. It holds the records of its own journal, a
    RuntimeWarning names the other journal, and nothing changes."""
    name = "v4.0.0-journaled-text"
    path = copy_of(name, tmp_path)
    upgraded = copy_of(name, tmp_path / "upgraded")
    VectorDatabase().load(str(upgraded))
    gc.collect()
    journal = path.with_name("journaled.zdb.zdbjournal")
    shutil.copytree(upgraded.with_name(journal.name), journal)
    lock = path.with_name("journaled.zdb.zdblock")
    lock.write_bytes(b"")
    os.chmod(lock, stat.S_IREAD)
    before = files_of(path.parent)
    try:
        if os.access(lock, os.W_OK):
            pytest.skip("this process writes through a read-only permission")
        with pytest.warns(RuntimeWarning) as warned:
            index = VectorDatabase().load(str(path), repair=repair)
        assert index.recovery["read_only"] is True
        holds(index, expected_of(name))
        beside, = [str(w.message) for w in warned if "opened read only" not in str(w.message)]
        assert beside == (
            f"The directory {path} is at format 4.0.0, and the journal beside it at {journal} "
            f"belongs to another directory that was at that path. The index holds the changes of "
            f"the directory and of its own journal, and none of the others. If you do not need "
            f"the others, move that journal away, and this warning stops. Otherwise put back the "
            f"directory that the journal belongs to, and load that.")
        del index
        gc.collect()
        assert files_of(path.parent) == before
    finally:
        os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)


def test_a_version_1_journal_the_directory_does_not_hold_gives_a_warning(tmp_path):
    """A journal of format version 1 that holds a change past the last one of a
    directory with a journal of its own stays where it is, and load() gives a
    RuntimeWarning that names it."""
    source = copy_of("v3.0.0-journaled", tmp_path)
    index = VectorDatabase().load(str(source), checkpoint_only=True)
    path = tmp_path / "beside.zdb"
    index.journal_to(str(path))
    count = len(index)
    del index
    gc.collect()
    beside = tmp_path / "beside.zdb.zdbwal"
    shutil.copy(source.with_name("journaled.zdb.zdbwal"), beside)
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message) for w in warned] == [
        f"The directory {path} has a second journal beside it at {beside}, in the format of an "
        f"earlier release, and nothing on the disk shows that the directory holds every change in "
        f"it. The index holds the changes of the directory and of its own journal, and nothing "
        f"that only that file holds. If an upgrade of this directory stopped, or you do not need "
        f"that file, move it away, and this warning stops. Otherwise drop this index, move this "
        f"directory and its own journal away, put back the directory that the file belongs to, "
        f"and load that."]
    assert len(loaded) == count
    assert beside.is_file()


def test_a_version_1_journal_below_the_directory_goes_into_the_quarantine(tmp_path):
    """A journal of format version 1 whose last change is before the last one of a
    directory with a journal of its own goes whole into a folder of that
    journal's quarantine, and load() gives a RuntimeWarning that names the
    folder. The next load gives no warning."""
    path = copy_of("v3.0.0-journaled", tmp_path)
    file = path.with_name("journaled.zdb.zdbwal")
    held = file.read_bytes()
    index = VectorDatabase().load(str(path))
    index.add_metadata({"owner": "test"})
    index.checkpoint()
    count = len(index)
    del index
    gc.collect()
    file.write_bytes(held)
    folder = path.with_name("journaled.zdb.zdbjournal") / "quarantine" / "zdbwal-aside"
    with pytest.warns(RuntimeWarning) as warned:
        loaded = VectorDatabase().load(str(path))
    assert [str(w.message) for w in warned] == [
        f"The directory {path} had a journal in the format of an earlier release beside it at "
        f"{file}, and nothing on the disk shows that the directory holds every change in it. The "
        f"file is in {folder} now, and the index holds nothing that only that file holds. If an "
        f"upgrade of this directory stopped, or could not delete the file, nothing is missing, "
        f"and you can delete that folder. To get the changes in the file, put the directory that "
        f"it belongs to at another path, move the file beside it under the same name with .zdbwal "
        f"at the end, and load that path."]
    assert len(loaded) == count
    del loaded
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == count
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {file.name: held}


def test_a_version_1_journal_counts_only_its_records_above_the_checkpoint(tmp_path):
    """recovery's first_sequence is the first sequence above the checkpoint,
    and records_in_journal counts the records above it the load kept, for a
    journal of format version 1 as for a journal of segments. A checkpoint at
    the journal's last whole record leaves none above it."""
    path = copy_of("v3.0.0-journaled", tmp_path)
    m = manifest(path)
    m["journal"]["sequence"] = 72
    (path / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8", newline="\n")
    index, _ = loaded_with_warnings(path)
    recovery = index.recovery
    assert (recovery["first_sequence"], recovery["records_in_journal"]) == (73, 0), recovery


def test_no_load_has_written_to_a_journaled_fixture():
    """No load has written to a fixture: each holds its file at journal format
    version 1 of the recorded length, no journal of segments and no lock
    file, and declares the format version its expected.json records."""
    for name in NAMES:
        folder = FIXTURES / name
        expected = expected_of(name)
        assert (folder / "journaled.zdb.zdbwal").stat().st_size == expected["journal_bytes"]
        assert not (folder / "journaled.zdb.zdbjournal").exists()
        assert not (folder / "journaled.zdb.zdblock").exists()
        assert manifest(folder / "journaled.zdb")["format_version"] == expected["format_version"]


# The fields every release from 0.5.0 to 0.13.0 parses before its version
# check, and their types.
OLDER_FIELDS = {
    "format_version": str, "zeusdb_version": str, "created_at": str, "saved_at": str,
    "total_vectors": int, "index_type": str, "has_quantization": bool,
    "quantization_trained": bool, "storage_mode": str, "files_included": list,
    "files_excluded": list, "total_size_mb": (int, float),
}


def test_a_5_0_0_manifest_keeps_what_older_releases_parse(tmp_path):
    """The twelve fields older releases need to reach their version check,
    the journal record 0.11.0 to 0.13.0 parse, and the identity 0.12.0 and
    0.13.0 parse, each in the names and types those releases read."""
    rng = np.random.default_rng(5)
    plain = VectorDatabase().create("hnsw", dim=8, expected_size=50)
    assert plain.add({"ids": [f"r{i}" for i in range(5)],
                      "embeddings": rng.standard_normal((5, 8)).astype(np.float32)}).is_success()
    unjournaled = tmp_path / "plain.zdb"
    plain.save(str(unjournaled))
    journaled = tmp_path / "journaled.zdb"
    plain.journal_to(str(journaled))
    for path in (unjournaled, journaled):
        m = manifest(path)
        for field, kind in OLDER_FIELDS.items():
            assert isinstance(m[field], kind), (path.name, field)
        assert m["format_version"] == "5.0.0"
        identity = m["identity"]
        assert isinstance(identity["collection_id"], str) and len(identity["collection_id"]) == 32
        assert isinstance(identity["generation"], int) and identity["generation"] >= 1
        assert isinstance(identity["snapshot"], str) and len(identity["snapshot"]) == 32
        assert isinstance(identity["sequence"], int)
    record = manifest(journaled)["journal"]
    assert isinstance(record["file"], str) and record["file"] == "journaled.zdb.zdbjournal"
    assert isinstance(record["sequence"], int)
    assert record["collection_id"] == manifest(journaled)["identity"]["collection_id"]
    assert "journal" not in manifest(unjournaled)


# ============================================================================
# THE UNJOURNALED FIXTURES
# ============================================================================

DIRECTORIES = [
    "v1.0.0-raw", "v1.1.0-pq", "v1.2.0-int8", "v2.0.0-text", "v2.1.0-text-int8",
    "v4.0.0-raw-cosine", "v4.0.0-raw-l2", "v4.0.0-raw-l1", "v4.0.0-raw-dot",
    "v4.0.0-pq-cosine", "v4.0.0-pq-l2-raw",
    "v4.0.0-int8-cosine", "v4.0.0-int8-l2", "v4.0.0-int8-l1", "v4.0.0-int8-dot",
]
# The fixtures whose graph keeps raw vectors beside its codes.
KEEPS_RAW = {"v1.1.0-pq", "v4.0.0-pq-l2-raw"}


def index_copy(name, tmp_path):
    """A copy of the fixture `name`'s directory, to load."""
    target = tmp_path / name
    shutil.copytree(FIXTURES / name, target)
    return target / "index.zdb"


def holds_recorded(index, expected):
    """Every record held, none absent held, and every record expected.json
    records held with its vector bit for bit and its metadata, or, for a
    fixture of 1,000 records, a digest of every vector and every record's
    metadata in id order, and the term count."""
    count, absent = expected["records"], expected["absent"]
    ids = [f"r{i}" for i in range(count + len(absent)) if f"r{i}" not in absent]
    held = {r["id"]: r for r in index.get_records(ids, return_vector=True)}
    assert len(held) == count
    assert len(index) == count
    for name in absent:
        assert name not in index
    hex_of = lambda vector: np.asarray(vector, dtype="<f4").tobytes().hex()
    for name, want in (expected.get("every") or expected["sampled"]).items():
        assert hex_of(held[name]["vector"]) == want["vector"], name
        assert held[name]["metadata"] == want["metadata"], name
    if "vectors_sha256" in expected:
        vectors = b"".join(np.asarray(held[i]["vector"], dtype="<f4").tobytes() for i in ids)
        metadata = "\n".join(json.dumps(held[i]["metadata"], sort_keys=True, separators=(",", ":"))
                              for i in ids)
        assert hashlib.sha256(vectors).hexdigest() == expected["vectors_sha256"]
        assert hashlib.sha256(metadata.encode("utf-8")).hexdigest() == expected["metadata_sha256"]
    stats = index.get_stats()
    if expected["term_count"] is None:
        assert "term_count" not in stats
    else:
        assert int(stats["term_count"]) == expected["term_count"]


def pages(index):
    """The pages of a fixed set of queries, each as an id and a score per hit."""
    queries = np.random.default_rng(6026).standard_normal((8, 8)).astype(np.float32)
    return [[(hit["id"], hit["score"]) for hit in index.search(query.tolist(), top_k=10)]
            for query in queries]


@pytest.mark.parametrize("name", DIRECTORIES)
def test_every_directory_fixture_opens_with_every_record_it_recorded(tmp_path, name):
    """Each fixture opens at the format its expected.json records with every
    record it recorded. Its version 1 dump is read rather than rebuilt, but
    for the 1.0.0 fixture's two-file dump, which no build reads."""
    expected = expected_of(name)
    index = VectorDatabase().load(str(index_copy(name, tmp_path)))
    holds_recorded(index, expected)
    assert index.recovery["format_version"] == expected["format_version"]
    assert index.recovery["graph_rebuilt"] is (name == "v1.0.0-raw")


@pytest.mark.parametrize("name", DIRECTORIES)
def test_every_directory_fixture_saves_at_5_0_0_with_the_same_pages(tmp_path, name):
    """A save of the opened fixture writes the directory at 5.0.0, each row
    in its version 2 dump alone, beside vectors.bin only where the graph
    keeps raw vectors, and the directory reopens, its dump read, with every
    record and the pages the fixture gave before the save."""
    expected = expected_of(name)
    index = VectorDatabase().load(str(index_copy(name, tmp_path)))
    before = pages(index)
    saved = tmp_path / f"{name}-saved.zdb"
    index.save(str(saved))
    del index
    gc.collect()
    m = manifest(saved)
    assert m["format_version"] == "5.0.0"
    for absent in ("pq_codes.bin", "int8_rows.zdbint8", "hnsw_index.hnsw.graph",
                   "hnsw_index.hnsw.data"):
        assert absent not in m["files_included"], absent
        assert not (saved / absent).exists(), absent
    assert ("vectors.bin" in m["files_included"]) is (name in KEEPS_RAW)
    assert (saved / "hnsw_index.zdbgraph").read_bytes()[8:12] == (2).to_bytes(4, "little")
    reopened = VectorDatabase().load(str(saved))
    assert reopened.recovery["graph_rebuilt"] is False
    holds_recorded(reopened, expected)
    assert pages(reopened) == before


def test_no_load_has_written_to_a_directory_fixture():
    """No load has written to a fixture: each declares the format version its
    expected.json records, every file its manifest names is present at the
    length the manifest records, and nothing sits beside the directory."""
    for name in DIRECTORIES:
        folder = FIXTURES / name
        assert sorted(p.name for p in folder.iterdir()) == ["expected.json", "index.zdb"], name
        m = manifest(folder / "index.zdb")
        assert m["format_version"] == expected_of(name)["format_version"], name
        for file, entry in m.get("file_digests", {}).items():
            assert (folder / "index.zdb" / file).stat().st_size == entry["bytes"], (name, file)
        for file in m["files_included"]:
            if file not in ("hnsw_index.hnsw.graph", "hnsw_index.hnsw.data"):
                assert (folder / "index.zdb" / file).is_file(), (name, file)


# ============================================================================
# EVERY FIXTURE SAVED AT 5.0.0
# ============================================================================

def opened_copy(name, tmp_path):
    """A copy of the fixture `name`, journaled or not, and the directory in it
    to load."""
    return copy_of(name, tmp_path) if name in NAMES else index_copy(name, tmp_path)


def everything(index):
    """Every record the index holds, by id, as its vector's float32 bytes in
    hexadecimal and its metadata."""
    ids = [record_id for record_id, _ in index.list(number=len(index) + 1)]
    assert len(ids) == len(index)
    return {record["id"]: (np.asarray(record["vector"], dtype="<f4").tobytes().hex(),
                           record["metadata"])
            for record in index.get_records(ids, return_vector=True)}


@pytest.mark.parametrize("name", NAMES + DIRECTORIES)
def test_every_fixture_saved_at_5_0_0_opens_again_with_the_same_records(tmp_path, name):
    """Each fixture, loaded and written into a new folder, by save(), or by
    backup() for a journaled one, whose save is its own checkpoint, is written
    at 5.0.0, and the copy opens with every record the load held, each with
    its vector bit for bit and its metadata, and with no other record."""
    index = VectorDatabase().load(str(opened_copy(name, tmp_path)))
    held = everything(index)
    saved = tmp_path / f"{name}-saved.zdb"
    if name in NAMES:
        index.backup(str(saved))
    else:
        index.save(str(saved))
    del index
    gc.collect()
    assert manifest(saved)["format_version"] == "5.0.0"
    reopened = VectorDatabase().load(str(saved))
    assert everything(reopened) == held


# ============================================================================
# A VALUE A LOAD OF 5.0.0 REFUSES
# ============================================================================

# A created_at that is not an RFC 3339 time.
NOT_A_TIME = "9999999999999999999999999999999999999999"


def loaded_with_warnings(path):
    """The index a load of `path` opens, and the words of every
    RuntimeWarning the load raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = VectorDatabase().load(str(path))
    return index, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("name,saved_at", [
    ("v4.0.0-raw-l2", None), ("v4.0.0-raw-l2", "yesterday"), ("v3.0.0-journaled", None),
])
def test_a_created_at_that_is_not_an_rfc_3339_time_is_replaced_at_the_load(tmp_path, name,
                                                                          saved_at):
    """A directory below 5.0.0 whose created_at is no time a load reads opens
    with its saved_at in its place, or with the time of the load where its
    saved_at is not one either. A save of it, and the upgrade a journaled
    directory takes at its load, write a manifest the next load opens with
    nothing replaced. The load's RuntimeWarning and index.recovery each name
    the value recorded and the value taken."""
    path = opened_copy(name, tmp_path)
    original = manifest(path)
    rewritten = dict(original, created_at=NOT_A_TIME)
    if saved_at is not None:
        rewritten["saved_at"] = saved_at
    (path / "manifest.json").write_text(json.dumps(rewritten, indent=2), encoding="utf-8",
                                        newline="\n")

    index, messages = loaded_with_warnings(path)
    first = index.recovery
    count = len(index)
    if name in NAMES:
        written = path
    else:
        written = tmp_path / f"{name}-saved.zdb"
        index.save(str(written))
    del index
    gc.collect()
    reopened, again = loaded_with_warnings(written)
    assert len(reopened) == count
    assert again == []
    assert reopened.recovery["replaced"] == []

    taken = manifest(written)["created_at"]
    if saved_at is None:
        assert taken == original["saved_at"]
    else:
        assert taken not in (NOT_A_TIME, saved_at)
    [entry] = first["replaced"]
    assert (entry["file"], entry["field"], entry["recorded"], entry["taken"]) == (
        "manifest.json", "created_at", NOT_A_TIME, taken)
    assert NOT_A_TIME in entry["detail"] and taken in entry["detail"]
    [message] = messages
    assert NOT_A_TIME in message and taken in message


# ============================================================================
# A SAVED_AT BELOW 5.0.0 THAT IS NOT AN RFC 3339 TIME
# ============================================================================

def with_saved_at(name, tmp_path, saved_at):
    """A copy of the fixture `name` whose manifest records `saved_at`, and the
    directory in it to load."""
    path = opened_copy(name, tmp_path)
    (path / "manifest.json").write_text(json.dumps(dict(manifest(path), saved_at=saved_at),
                                                   indent=2), encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("name, how", [
    ("v4.0.0-raw-l2", {}), ("v4.0.0-journaled-text", {"checkpoint_only": True}),
], ids=["unjournaled", "journaled-checkpoint-only"])
def test_a_saved_at_that_is_not_an_rfc_3339_time_reads_as_none_below_5_0_0(tmp_path, name, how):
    """A directory below 5.0.0 whose manifest records saved_at as anything
    but a time a load reads opens with identity's saved_at None beside the
    snapshot it records, since that manifest records no save time."""
    path = with_saved_at(name, tmp_path, "yesterday")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        index = VectorDatabase().load(str(path), **how)
    assert index.identity["snapshot"] is not None
    assert index.identity["saved_at"] is None
    del index
    gc.collect()


def test_a_journaled_upgrade_reports_the_time_of_its_own_save(tmp_path):
    """A journaled directory below 5.0.0 that opens for writing upgrades at
    its load, and identity's saved_at is the time its manifest records for
    that save."""
    path = with_saved_at("v4.0.0-journaled-text", tmp_path, "yesterday")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        index = VectorDatabase().load(str(path))
    written = manifest(path)
    assert written["format_version"] == "5.0.0"
    assert index.identity["saved_at"] == written["saved_at"] != "yesterday"
    del index
    gc.collect()


# ============================================================================
# THE LARGEST GENERATION
# ============================================================================

# What every save of a directory at the largest generation is refused with.
AT_THE_LARGEST = (
    "This collection was read from a directory recording generation 18446744073709551615, the "
    "largest a manifest can hold, so no save can record the one after it. No release writes that "
    "generation, so the directory's manifest was edited.")


def files_of(folder):
    """Every file under `folder` but the lock, with its bytes."""
    return sorted((p.relative_to(folder).as_posix(), p.read_bytes())
                  for p in folder.rglob("*") if p.is_file() and p.suffix != ".zdblock")


@pytest.mark.parametrize("name", ["v4.0.0-journaled-text", "v4.0.0-raw-l2"])
def test_a_directory_at_the_largest_generation_refuses_every_save(tmp_path, name):
    """A directory below 5.0.0 whose identity records the largest generation a
    manifest can hold refuses every save in the words that name it. A
    journaled one, whose load would upgrade it by a save, opens read only: its
    journal is replayed in memory, nothing on disk changes, a RuntimeWarning
    gives those words, and every change, checkpoint() and save is refused in
    them. An unjournaled one opens as it did and takes changes."""
    path = opened_copy(name, tmp_path)
    m = manifest(path)
    m["identity"]["generation"] = 2 ** 64 - 1
    (path / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8", newline="\n")
    before = files_of(path.parent)

    index, messages = loaded_with_warnings(path)
    copy = tmp_path / "copy.zdb"
    if name in NAMES:
        holds(index, expected_of(name))
        assert index.recovery["read_only"] is True
        assert index.recovery["read_only_reason"] == AT_THE_LARGEST
        [message] = messages
        assert AT_THE_LARGEST in message and "opened read only" in message
        refused = index.add({"ids": ["new"], "embeddings": np.zeros((1, 8), dtype=np.float32)})
        assert refused.total_errors == 1 and AT_THE_LARGEST in refused.errors[0], refused.errors
        for change in (lambda: index.remove_point("r0"),
                       lambda: index.checkpoint(),
                       lambda: index.save(str(path)),
                       lambda: index.save(str(copy)),
                       lambda: index.backup(str(copy))):
            with pytest.raises(RuntimeError) as refusal:
                change()
            assert AT_THE_LARGEST in str(refusal.value)
    else:
        assert index.recovery["read_only"] is False
        assert messages == []
        added = index.add({"ids": ["new"], "embeddings": np.zeros((1, 8), dtype=np.float32)})
        assert added.is_success(), added.errors
        with pytest.raises(RuntimeError) as refusal:
            index.save(str(copy))
        assert AT_THE_LARGEST in str(refusal.value)
    del index
    gc.collect()
    assert not copy.exists()
    assert files_of(path.parent) == before


# ============================================================================
# A VALUE PAST THE BOUND ON A VECTOR'S NORM
# ============================================================================

# What a load's reason for a value past the bound says after the value.
PAST_THE_BOUND = " This build writes no such value, so the collection is read only."
# The bound, 2^62, in the words of a stored vector or a codebook value.
BOUND_WORDS = "2^62 (4.611686018427388e18)"


def set_float(directory, name, at, value):
    """The four bytes at `at` of the framed artefact `name` set to `value`,
    framed again, and the manifest's record of the file made to agree."""
    path = directory / name
    _, _, payload = unframe(path.read_bytes())
    payload = bytearray(payload)
    payload[at:at + 4] = struct.pack("<f", value)
    reframe(path, payload=bytes(payload))
    repair_manifest(directory, name)


def set_in_version_1_row(directory, node, at, value):
    """The four bytes at `at` of node `node`'s row in the version 1 dump of
    `directory` set to `value`, the dump's checksum and the manifest's record
    of it made to agree. The rows follow the 96 byte header, the layer table
    of 16 counts, every node's eight byte origin id and the adjacency."""
    path = directory / "hnsw_index.zdbgraph"
    blob = bytearray(path.read_bytes())
    width = int.from_bytes(blob[20:24], "little") * (4 if blob[17] == 1 else 1)
    rows = (96 + 64 + 8 * int.from_bytes(blob[40:48], "little")
            + int.from_bytes(blob[64:72], "little"))
    start = rows + node * width + at
    blob[start:start + 4] = struct.pack("<f", value)
    end = len(blob) - 16
    blob[end:end + 8] = checksum(bytes(blob[96:end])).to_bytes(8, "little")
    path.write_bytes(bytes(blob))
    repair_manifest(directory, "hnsw_index.zdbgraph")


def a_scale_of_1e30(path):
    set_float(path, "int8_scales.zdbint8", 0, 1e30)
    return (r"int8_scales\.zdbint8 holds a scale of (\S+) at dimension 0, past (\S+), the largest "
            r"scale vectors whose norm is within 2\^62 fit\.",
            [float(np.float32(1e30)), float(np.float32(2.0 ** 62) / np.float32(127))])


def a_codebook_value_of_5e18(path):
    _, _, payload = unframe((path / "pq_centroids.bin").read_bytes())
    width = int.from_bytes(payload[4:8], "little")
    set_float(path, "pq_centroids.bin", 8 + 4 * width, 5e18)
    return (r"pq_centroids\.bin holds (\S+) at value 0 of centroid 1 of subvector 0, past "
            + re.escape(BOUND_WORDS) + r", the largest value a codebook fitted to vectors whose "
            r"norm is within 2\^62 holds\.",
            [float(np.float32(5e18))])


def a_raw_vector_of_norm_1e19(path):
    set_float(path, "vectors.bin", 4 + 4 + 4, 1e19)
    return (r"vectors\.bin holds the vector of 'r\d+', whose Euclidean norm is (\S+), past "
            + re.escape(BOUND_WORDS) + r", the largest norm an index under l2 takes\.",
            None)


def a_dump_row_of_norm_1e19(path):
    set_in_version_1_row(path, 2, 4, 1e19)
    return (r"hnsw_index\.zdbgraph holds the vector of 'r\d+', whose Euclidean norm is (\S+), "
            r"past " + re.escape(BOUND_WORDS) + r", the largest norm an index under l2 takes\.",
            None)


@pytest.mark.parametrize("name,edit", [
    ("v4.0.0-int8-l2", a_scale_of_1e30),
    ("v4.0.0-pq-l2-raw", a_codebook_value_of_5e18),
    ("v4.0.0-pq-l2-raw", a_raw_vector_of_norm_1e19),
    ("v4.0.0-journaled-text", a_dump_row_of_norm_1e19),
])
def test_a_directory_holding_a_value_past_the_bound_opens_read_only(tmp_path, name, edit):
    """A directory holding a value past the bound on a vector's norm, here a
    scale, a codebook value or a raw vector past what vectors within it give,
    every value finite, opens read only, whether or not it is journaled:
    nothing on disk changes, a RuntimeWarning names the value, the file and
    the bound, and every change, checkpoint() and save is refused in the same
    words. Its searches run."""
    path = opened_copy(name, tmp_path)
    pattern, values = edit(path)
    before = files_of(path.parent)

    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is True
    reason = index.recovery["read_only_reason"]
    assert reason.endswith(PAST_THE_BOUND), reason
    found = re.fullmatch(pattern + re.escape(PAST_THE_BOUND), reason)
    assert found, reason
    named = [float(group) for group in found.groups()]
    if values is None:
        assert 9.9e18 < named[0] < 1.1e19, reason
    else:
        # A codebook value and a scale are float32 values, named as such.
        assert [np.float32(n) for n in named] == [np.float32(v) for v in values], reason
    [message] = messages
    assert reason in message and "opened read only" in message, message

    hits = index.search([0.25] * index.dim, top_k=5)
    assert len(hits) == 5
    copy = tmp_path / "copy.zdb"
    first = index.list(number=1)[0][0]
    refused = index.add({"ids": ["new"], "embeddings": np.zeros((1, index.dim), dtype=np.float32)})
    assert refused.total_errors == 1 and reason in refused.errors[0], refused.errors
    for change in (lambda: index.remove_point(first),
                   lambda: index.checkpoint(),
                   lambda: index.save(str(path)),
                   lambda: index.save(str(copy)),
                   lambda: index.backup(str(copy))):
        with pytest.raises(RuntimeError) as refusal:
            change()
        assert reason in str(refusal.value)
    del index
    gc.collect()
    assert not copy.exists()
    assert files_of(path.parent) == before


@pytest.mark.parametrize("call", ["save", "backup", "journal_to"])
@pytest.mark.parametrize("edit", ["bound", "generation"])
def test_a_refused_write_into_another_directory_creates_nothing_there(tmp_path, edit, call):
    """A collection read only for a value past the bound, or read from the
    largest generation, refuses a save, a backup and a journal into another
    directory before it takes the target's lock, so neither the folders the
    target would sit in nor the lock file beside it are created, and no
    journal is attached."""
    if edit == "bound":
        path = opened_copy("v4.0.0-pq-l2-raw", tmp_path)
        a_raw_vector_of_norm_1e19(path)
    else:
        path = opened_copy("v4.0.0-raw-l2", tmp_path)
        at_the_largest_generation(path)
    index, _ = loaded_with_warnings(path)
    target = tmp_path / "new" / "deeper" / "copy.zdb"
    with pytest.raises(RuntimeError):
        getattr(index, call)(str(target))
    assert not (tmp_path / "new").exists()
    assert index.journal_path is None


def set_in_version_2_row(directory, node, values):
    """The leading values of node `node`'s row in the version 2 dump of
    `directory` set to `values`, each region and the header sealed again and
    the manifest's record of the dump made to agree. The rows follow the 128
    byte header and the identity region, whose length the header holds."""
    path = directory / "hnsw_index.zdbgraph"
    data = bytearray(path.read_bytes())
    width = int.from_bytes(data[20:24], "little") * 4
    start = 128 + int.from_bytes(data[48:56], "little") + node * width
    for k, value in enumerate(values):
        data[start + 4 * k:start + 4 * k + 4] = struct.pack("<f", value)
    path.write_bytes(bytes(data))
    reseal_dump(path)
    repair_manifest(directory, "hnsw_index.zdbgraph")


def overflowing_directory(tmp_path, space, values):
    """A directory this build saves under `space`, of 200 records each
    holding the field `all`, with the leading values of the rows of nodes 0
    to 3 set to `values`."""
    path = tmp_path / f"{space}.zdb"
    rng = np.random.default_rng(706)
    index = VectorDatabase().create("hnsw", dim=8, space=space, expected_size=250)
    result = index.add({"ids": [f"r{i}" for i in range(200)],
                        "embeddings": rng.standard_normal((200, 8)).astype(np.float32),
                        "metadatas": [{"all": 1} for _ in range(200)]})
    assert result.is_success(), result.errors
    index.save(str(path))
    del index
    gc.collect()
    for node in range(4):
        set_in_version_2_row(path, node, values)
    return path


@pytest.mark.parametrize("through", ["graph", "exact scan"])
@pytest.mark.parametrize("space, values, query", [
    ("dot", [1e38, -1e38], [1e10, 1e10] + [0.0] * 6),
    ("cosine", [3e38, -3e38] * 4, [1.0] * 8),
], ids=["dot", "cosine"])
def test_a_distance_that_is_not_a_number_orders_as_the_farthest(tmp_path, space, values, query,
                                                                 through):
    """A raw row whose inner product with a query passes what a float32
    holds with both signs is at a distance that is not a number: under dot a
    row past the bound, which opens the directory read only, and under cosine
    a row that is not unit length, which opens it as it would. A search
    through the graph and an exact scan each answer, with no such row ahead
    of a row at a distance that is a number and each such row scored as
    infinity, and the index answers the next call."""
    path = overflowing_directory(tmp_path, space, values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        index = VectorDatabase().load(str(path))
    assert index.recovery["read_only"] is (space == "dot"), index.recovery
    every = [f"r{i}" for i in range(200)]
    overflowed = {record["id"] for record in index.get_records(every, return_vector=True)
                  if any(abs(value) > 1e30 for value in record["vector"])}
    assert len(overflowed) == 4, overflowed
    kwargs = {} if through == "graph" else {"filter": {"all": 1}}
    hits = index.search(query, top_k=200, **kwargs)
    scores = [hit["score"] for hit in hits]
    assert hits and not any(math.isnan(score) for score in scores), scores[:8]
    assert scores == sorted(scores), scores[:8]
    first = next((at for at, hit in enumerate(hits) if hit["id"] in overflowed), None)
    if first is not None:
        assert all(hit["score"] == math.inf for hit in hits[first:]), hits[first:first + 8]
    assert len(index.search(query, top_k=3)) == 3


def test_an_int8_index_whose_scales_take_a_dot_product_past_a_float32_opens_and_searches(tmp_path):
    """The 4.0.0 scalar fixture under dot with every scale at 1e30, past the
    largest one vectors within 2^62 fit, opens read only, as the load
    documents for a scale past the bound, though a query and a row it
    decodes can then give a dot product past what a float32 holds with both
    signs, as the load's own timing of its graph does. A search answers with
    no score that is not a number."""
    path = opened_copy("v4.0.0-int8-dot", tmp_path)
    for at in range(0, 32, 4):
        set_float(path, "int8_scales.zdbint8", at, 1e30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        index = VectorDatabase().load(str(path))
    assert index.recovery["read_only"] is True, index.recovery
    hits = index.search([1e10 if k % 2 == 0 else -1e10 for k in range(8)], top_k=10)
    assert hits and not any(math.isnan(hit["score"]) for hit in hits), hits


REMOVED_NODE = 5


@pytest.mark.parametrize("name", ["v4.0.0-raw-l2", "v4.0.0-raw-dot", "v4.0.0-raw-l1"])
def test_a_removed_records_vector_past_the_bound_opens_the_directory_read_only(tmp_path, name):
    """The version 1 dump of each raw fixture this runs on keeps the node of a
    record its directory does not hold, with its vector, and a load keeps that
    node in the graph. Where that vector's Euclidean norm passes 2^62, the
    directory holds a value past the bound as one holding a live record's
    does: it opens read only with a RuntimeWarning naming the vector, and no
    save writes it again."""
    path = opened_copy(name, tmp_path)
    set_in_version_1_row(path, REMOVED_NODE, 4, 1e19)
    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is True, (index.recovery, messages)
    reason = index.recovery["read_only_reason"]
    assert reason.startswith("hnsw_index.zdbgraph holds the vector of a removed or replaced "
                             "record, whose Euclidean norm is "), reason
    assert reason.endswith(PAST_THE_BOUND), reason
    [message] = messages
    assert reason in message and "opened read only" in message, message
    copy = tmp_path / "copy.zdb"
    with pytest.raises(RuntimeError) as refusal:
        index.save(str(copy))
    assert reason in str(refusal.value)
    del index
    gc.collect()
    assert not copy.exists()


# ============================================================================
# A SPARSE VALUE PAST THE BOUND ON ITS MAGNITUDE
# ============================================================================

# The bound on a sparse value and on a term weighting k1, 2^40, in the words
# of a load's reason.
SPARSE_BOUND_WORDS = "2^40 (1.099511627776e12)"


def a_sparse_value_of_the_largest_float(path):
    """The first value of the first record the text space's postings hold
    set to the largest float32. The payload holds the slot count and the
    live count, then each record's id, its count, its dims and its values."""
    name = "spaces/text/postings.zdbsparse"
    _, _, payload = unframe((path / name).read_bytes())
    count = int.from_bytes(payload[12:16], "little")
    largest = float(np.finfo(np.float32).max)
    set_float(path, name, 16 + 4 * count, largest)
    return (r"spaces/text/postings\.zdbsparse holds the sparse value (\S+) at index 0 of "
            r"'([^']+)', past " + re.escape(SPARSE_BOUND_WORDS)
            + r", the largest magnitude a sparse space takes\.", largest)


def a_term_weighting_k1_of_2e12(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config["spaces"][0]["index"]["weighting"]["k1"] = 2e12
    (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8",
                                      newline="\n")
    repair_manifest(path, "config.json")
    return (r"config\.json holds a term weighting k1 of (\S+), past "
            + re.escape(SPARSE_BOUND_WORDS) + r", the largest k1 a sparse space takes\.", 2e12)


@pytest.mark.parametrize("name,edit", [
    ("v2.0.0-text", a_sparse_value_of_the_largest_float),
    ("v4.0.0-journaled-text", a_sparse_value_of_the_largest_float),
    ("v2.0.0-text", a_term_weighting_k1_of_2e12),
    ("v4.0.0-journaled-text", a_term_weighting_k1_of_2e12),
])
def test_a_directory_holding_a_sparse_value_past_the_bound_opens_read_only(tmp_path, name, edit):
    """A directory holding a sparse value whose magnitude passes 2^40, or a
    term weighting k1 past 2^40, every value finite, opens read only, whether
    or not it is journaled: nothing on disk changes, a RuntimeWarning names the
    value, the file and the bound, and every change, checkpoint() and save is
    refused in the same words. Its searches run, a text arm among them."""
    path = opened_copy(name, tmp_path)
    pattern, value = edit(path)
    before = files_of(path.parent)

    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is True
    reason = index.recovery["read_only_reason"]
    found = re.fullmatch(pattern + re.escape(PAST_THE_BOUND), reason)
    assert found, reason
    assert np.float32(float(found.group(1))) == np.float32(value), reason
    if found.re.groups == 2:
        assert found.group(2) in index, reason
    [message] = messages
    assert reason in message and "opened read only" in message, message

    assert len(index.search([0.25] * index.dim, top_k=5)) == 5
    assert len(index.query(arms=[{"vector": [0.25] * index.dim}, {"text": "absent"}],
                           top_k=5)) == 5
    copy = tmp_path / "copy.zdb"
    first = index.list(number=1)[0][0]
    refused = index.add({"ids": ["new"], "embeddings": np.zeros((1, index.dim), dtype=np.float32)})
    assert refused.total_errors == 1 and reason in refused.errors[0], refused.errors
    for change in (lambda: index.remove_point(first),
                   lambda: index.checkpoint(),
                   lambda: index.save(str(path)),
                   lambda: index.save(str(copy)),
                   lambda: index.backup(str(copy))):
        with pytest.raises(RuntimeError) as refusal:
            change()
        assert reason in str(refusal.value)
    del index
    gc.collect()
    assert not copy.exists()
    assert files_of(path.parent) == before


# ============================================================================
# THE WORDS OF A REPLACED CREATED_AT AND OF A REPAIR READ ONLY
# ============================================================================

@pytest.mark.parametrize("name", ["v4.0.0-raw-l2", "v3.0.0-journaled"])
def test_the_detail_of_a_replaced_created_at_is_one_sentence(tmp_path, name):
    """The detail `recovery["replaced"]` and the warning carry reads as one
    sentence."""
    path = opened_copy(name, tmp_path)
    original = manifest(path)
    (path / "manifest.json").write_text(json.dumps(dict(original, created_at=NOT_A_TIME),
                                                   indent=2), encoding="utf-8", newline="\n")
    index, messages = loaded_with_warnings(path)
    [entry] = index.recovery["replaced"]
    assert entry["detail"] == (
        f"manifest.json records created_at as '{NOT_A_TIME}', which is not an RFC 3339 time "
        f"and which a load of format 5.0.0 refuses, so the load took '{original['saved_at']}', "
        f"its saved_at, in its place")
    [message] = messages
    assert entry["detail"] in message


def damage_version_1_journal(path):
    """Flip one byte a third of the way into the version 1 journal beside
    `path`, inside a record with whole records after it."""
    wal = path.parent / (path.name + ".zdbwal")
    data = bytearray(wal.read_bytes())
    data[64 + (len(data) - 64) // 3] ^= 0x40
    wal.write_bytes(bytes(data))


def at_the_largest_generation(path):
    m = manifest(path)
    m["identity"]["generation"] = 2 ** 64 - 1
    (path / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("edit", [at_the_largest_generation, a_dump_row_of_norm_1e19],
                         ids=["generation", "bound"])
def test_a_repair_read_only_for_its_generation_or_a_bound_names_that_reason(tmp_path, edit):
    """A repair that opens the index read only, for the largest generation
    or for a value past a bound, sets nothing aside, and its warning gives
    that reason and says every change, checkpoint and save is refused."""
    path = opened_copy("v4.0.0-journaled-text", tmp_path)
    edit(path)
    damage_version_1_journal(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = VectorDatabase().load(str(path), repair=True)
    recovery = index.recovery
    assert recovery["read_only"] is True
    assert recovery["damage"] is not None and recovery["repair"]["quarantine"] is None
    reason = recovery["read_only_reason"]
    if edit is at_the_largest_generation:
        assert reason == AT_THE_LARGEST
    else:
        assert reason.endswith(PAST_THE_BOUND), reason
    [message] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert message.endswith(
        f" left out of the replay. The directory was opened read only. {reason} Nothing on "
        f"the medium changed, and every change, checkpoint and save is refused."), message


# ============================================================================
# A DIRECTORY READ ONLY FOR ITS MEDIUM THAT HOLDS A VALUE PAST THE BOUND
# ============================================================================

def test_a_directory_read_only_for_its_medium_and_past_the_bound_refuses_a_save_elsewhere(
        tmp_path):
    """A journaled directory whose lock file this process cannot write and
    that holds a value past the bound opens read only for the value, so a
    save into another directory is refused in the value's words, as one
    into its own is."""
    path = opened_copy("v4.0.0-journaled-text", tmp_path)
    a_dump_row_of_norm_1e19(path)
    lock = path.parent / (path.name + ".zdblock")
    lock.write_bytes(b"")
    os.chmod(lock, stat.S_IREAD)
    copy = tmp_path / "copy.zdb"
    try:
        if os.access(lock, os.W_OK):
            pytest.skip("this process writes through a read-only permission")
        index, messages = loaded_with_warnings(path)
        assert index.recovery["read_only"] is True
        reason = index.recovery["read_only_reason"]
        assert reason.endswith(PAST_THE_BOUND), reason
        [message] = messages
        assert reason in message
        for write in (lambda: index.save(str(copy)), lambda: index.backup(str(copy))):
            with pytest.raises(RuntimeError) as refusal:
                write()
            assert reason in str(refusal.value)
        del index
        gc.collect()
    finally:
        os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)
    assert not copy.exists()


def test_a_directory_read_only_for_its_medium_at_the_largest_generation_names_the_generation(
        tmp_path):
    """A journaled directory below 5.0.0 at the largest generation whose lock
    file this process cannot write opens read only for the generation, which
    refuses a save into every directory, rather than for the medium, which
    refuses a save into its own alone."""
    path = opened_copy("v4.0.0-journaled-text", tmp_path)
    at_the_largest_generation(path)
    lock = path.parent / (path.name + ".zdblock")
    lock.write_bytes(b"")
    os.chmod(lock, stat.S_IREAD)
    try:
        if os.access(lock, os.W_OK):
            pytest.skip("this process writes through a read-only permission")
        index, messages = loaded_with_warnings(path)
        assert index.recovery["read_only"] is True
        assert index.recovery["read_only_reason"] == AT_THE_LARGEST
        [message] = messages
        assert AT_THE_LARGEST in message and "opened read only" in message
        del index
        gc.collect()
    finally:
        os.chmod(lock, stat.S_IREAD | stat.S_IWRITE)


# ============================================================================
# AN INVALID STORAGE_MODE IN QUANTIZATION.JSON
# ============================================================================

@pytest.mark.parametrize("config, cls, words", [
    ({"type": "pq", "subvectors": 2, "bits": 4, "training_size": 1000}, ValueError,
     ": storage_mode is 'bogus', and create() takes quantized_only or quantized_with_raw, so "
     "this file does not describe an index this build can rebuild."),
    ({"type": "int8"}, RuntimeError,
     ": storage_mode is 'bogus', and a scalar quantized index takes quantized_only alone"),
], ids=["pq", "int8"])
def test_an_invalid_storage_mode_in_quantization_json_names_the_file(tmp_path, config, cls,
                                                                     words):
    """A storage_mode create() refuses raises at load, naming the file, with
    the class every other rule of that file raises at load: ValueError under
    pq, as create() raises, and RuntimeError under int8."""
    index = VectorDatabase().create("hnsw", dim=8, expected_size=2000, quantization_config=config)
    path = tmp_path / "quantized.zdb"
    index.save(str(path))
    del index
    gc.collect()
    quant = json.loads((path / "quantization.json").read_text(encoding="utf-8"))
    quant["storage_mode"] = "bogus"
    (path / "quantization.json").write_text(json.dumps(quant, indent=2), encoding="utf-8",
                                           newline="\n")
    repair_manifest(path, "quantization.json")
    with pytest.raises(Exception) as refusal:
        VectorDatabase().load(str(path))
    assert type(refusal.value) is cls, type(refusal.value)
    text = str(refusal.value)
    assert text.endswith(words) and "quantization.json" in text, text


# ============================================================================
# THE COUNT REFUSAL BELOW 5.0.0 OF A SHORT PQ_CODES.BIN
# ============================================================================

def test_the_count_refusal_of_a_short_pq_codes_bin_says_the_count_read_it(tmp_path):
    """Below 5.0.0 a trained quantized_only directory takes its graph from
    the dump and counts its records from pq_codes.bin as well, and the
    refusal of a count that differs from config.json says so."""
    path = index_copy("v4.0.0-pq-cosine", tmp_path)
    codes = path / "pq_codes.bin"
    _, entries, payload = unframe(codes.read_bytes())
    width = int.from_bytes(payload[:4], "little")
    reframe(codes, payload=payload[:-(4 + width)], entries=entries - 1)
    repair_manifest(path, "pq_codes.bin")
    with pytest.raises(RuntimeError) as refusal:
        VectorDatabase().load(str(path))
    text = str(refusal.value)
    assert text.startswith("Restored record count does not match config.json: the directory "
                           "yields 998 records while config.json reports 999. "), text
    assert ("The graph came from the graph dump, and the records were counted from it and "
            "from the 998 codes pq_codes.bin holds.") in text, text


# ============================================================================
# A SAVED WEIGHTING HOLDING A KEY NO WEIGHTING READS
# ============================================================================

def a_text_directory(tmp_path):
    """A directory this build saves, holding six records and a text space
    named text under bm25."""
    index = VectorDatabase().create("hnsw", dim=8, sparse={"name": "text", "tokenizer": "simple"})
    index.add([{"id": f"r{i}", "vector": [float(i + j) for j in range(8)],
                "text": f"word{i} common"} for i in range(6)])
    path = tmp_path / "fresh" / "index.zdb"
    path.parent.mkdir()
    index.save(str(path))
    del index
    gc.collect()
    return path


@pytest.mark.parametrize("name", ["v2.0.0-text", "v4.0.0-journaled-text", "fresh"])
def test_a_saved_weighting_is_read_whatever_keys_it_records(tmp_path, name):
    """The refusal of a weighting's key that its weighting does not read
    applies to a declaration read from a caller alone. A directory whose
    config.json records such a key opens, at an earlier format or at 5.0.0:
    the weighting's own keys are read, the others ignored, and a save writes
    the weighting it read."""
    path = a_text_directory(tmp_path) if name == "fresh" else opened_copy(name, tmp_path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    weighting = config["spaces"][0]["index"]["weighting"]
    recorded = dict(weighting)
    weighting["K1"] = 9.5
    weighting["x"] = [2 ** 70]
    (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    repair_manifest(path, "config.json")

    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is False
    assert messages == []
    if name in NAMES:
        holds(index, expected_of(name))
    elif name in DIRECTORIES:
        holds_recorded(index, expected_of(name))
    else:
        assert len(index) == 6
    assert len(index.query(arms=[{"vector": [0.25] * index.dim}, {"text": "absent"}],
                           top_k=5)) == 5
    copy = tmp_path / "copy.zdb"
    index.backup(str(copy))
    saved = json.loads((copy / "config.json").read_text(encoding="utf-8"))
    assert saved["spaces"][0]["index"]["weighting"] == recorded


# ============================================================================
# A SPARSE SPACE NAME THAT LEADS OUTSIDE ITS DIRECTORY
# ============================================================================

# What every write of a directory whose sparse space is named ../../escape is
# refused with, and what such a directory opened read only names.
LEADS_OUTSIDE = (
    "This collection's sparse space is named '../../escape', which leads outside the directory a "
    "save writes, so a save would write the space's files outside that directory, where they "
    "could replace another index's files. Nothing is written for it. To keep its records, create "
    "an index whose sparse space has a name of one folder and add them to it.")


def named(path, name):
    """The sparse space of the directory `path` renamed `name`, its files
    moved where the system puts the folder of that name under spaces/, which
    is made as a save makes it, and the manifest made to agree, so config.json
    and the manifest name the space and its files by that name. The folder
    spaces stays, since Linux and macOS resolve a part '..' of a path through
    the folder before it."""
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    [space] = config["spaces"]
    old = f"spaces/{space['name']}/"
    space["name"] = name
    (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    os.makedirs(path / "spaces" / name, exist_ok=True)
    m = manifest(path)
    for at, artefact in enumerate(m["files_included"]):
        if artefact.startswith(old):
            moved = f"spaces/{name}/{artefact[len(old):]}"
            os.replace(path / artefact, os.path.normpath(path / moved))
            m["files_included"][at] = moved
            m["file_digests"][moved] = m["file_digests"].pop(artefact)
    (path / old).rmdir()
    (path / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8", newline="\n")
    repair_manifest(path, "config.json")


def every_file(folder):
    """Every file under `folder`, the lock files among them, with its bytes."""
    return sorted((p.relative_to(folder).as_posix(), p.read_bytes())
                  for p in folder.rglob("*") if p.is_file())


def damage_segment(path):
    """Flip one byte a third of the way into the one segment of the journal
    beside `path`, inside a record with whole records after it."""
    journal = path.parent / (path.name + ".zdbjournal")
    (segment,) = [p for p in journal.iterdir() if p.is_file()]
    data = bytearray(segment.read_bytes())
    data[128 + (len(data) - 128) // 3] ^= 0x40
    segment.write_bytes(bytes(data))


def a_journaled_text_directory(tmp_path):
    """A journaled directory this build saves, holding a text space named
    text, and four calls of three records each in its journal past its
    checkpoint."""
    index = VectorDatabase().create("hnsw", dim=8, expected_size=200,
                                    sparse={"name": "text", "tokenizer": "simple"})
    path = tmp_path / "journaled" / "index.zdb"
    path.parent.mkdir()
    index.journal_to(str(path))
    for call in range(4):
        index.add([{"id": f"r{call}-{i}", "vector": [float(call + i + j) for j in range(8)],
                    "text": f"word{i} common"} for i in range(3)])
    del index
    gc.collect()
    return path


@pytest.mark.parametrize("space", ["../../escape", "..\\..\\escape"],
                         ids=["slash", "backslash"])
@pytest.mark.parametrize("name", ["v2.0.0-text", "fresh"])
def test_a_directory_whose_sparse_space_name_leads_outside_it_opens_and_writes_nothing(
        tmp_path, name, space):
    """A directory whose sparse space carries a name that leads outside it
    opens and reads: every record, a text arm, and a change taken. Every save,
    backup and journal_to() of it, into its own path and into another, is
    refused with RuntimeError before anything is written, so no file under the
    folder changes, the lock files among them, and nothing is created. Both
    separators lead outside on every system."""
    path = a_text_directory(tmp_path) if name == "fresh" else opened_copy(name, tmp_path)
    named(path, space)
    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is False
    assert messages == []
    count = len(index)
    assert len(index.query(arms=[{"vector": [0.25] * index.dim}, {"text": "absent"}],
                           top_k=5)) == 5
    added = index.add({"id": "new", "vector": [0.5] * index.dim, "text": "fresh words"})
    assert added.is_success(), added.errors
    assert len(index) == count + 1
    words = LEADS_OUTSIDE.replace("'../../escape'", f"'{space}'")
    before = every_file(tmp_path)
    copy = tmp_path / "new" / "copy.zdb"
    for write in (lambda: index.save(str(path)), lambda: index.save(str(copy)),
                  lambda: index.backup(str(copy)), lambda: index.journal_to(str(copy))):
        with pytest.raises(RuntimeError) as refusal:
            write()
        assert str(refusal.value) == words
    assert index.journal_path is None
    assert every_file(tmp_path) == before
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("repair", [False, True], ids=["load", "repair"])
def test_a_journaled_directory_whose_sparse_space_name_leads_outside_it_opens_read_only(
        tmp_path, repair):
    """A journaled directory below 5.0.0 whose sparse space name leads
    outside it, whose load would upgrade it by a save, opens read only, and
    so does a repair of it: its journal is replayed in memory, nothing is set
    aside and nothing on disk changes, a RuntimeWarning gives the refusal's
    words, and every change, checkpoint() and save is refused in them."""
    path = opened_copy("v4.0.0-journaled-text", tmp_path)
    named(path, "../../escape")
    if repair:
        damage_version_1_journal(path)
    before = files_of(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = VectorDatabase().load(str(path), repair=repair)
    assert index.recovery["read_only"] is True
    assert index.recovery["read_only_reason"] == LEADS_OUTSIDE
    [message] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert LEADS_OUTSIDE in message and "read only" in message, message
    if repair:
        assert index.recovery["repair"]["quarantine"] is None
    else:
        holds(index, expected_of("v4.0.0-journaled-text"))
    refused = index.add({"id": "new", "vector": [0.5] * index.dim, "text": "fresh words"})
    assert refused.total_errors == 1 and LEADS_OUTSIDE in refused.errors[0], refused.errors
    copy = tmp_path / "copy.zdb"
    first = index.list(number=1)[0][0]
    for change in (lambda: index.remove_point(first),
                   lambda: index.checkpoint(),
                   lambda: index.save(str(path)),
                   lambda: index.save(str(copy)),
                   lambda: index.backup(str(copy))):
        with pytest.raises(RuntimeError) as refusal:
            change()
        assert LEADS_OUTSIDE in str(refusal.value)
    del index
    gc.collect()
    assert not copy.exists()
    assert files_of(tmp_path) == before


def test_a_journaled_directory_at_5_0_0_whose_sparse_space_name_leads_outside_it_opens(tmp_path):
    """A journaled directory at 5.0.0 whose sparse space name leads outside
    it opens with every record its journal holds and takes changes into its
    journal, and checkpoint(), a save into its own path and a backup are
    refused with RuntimeError before anything is written. The index holds
    its directory's lock file for its life, so the files compared are every
    other."""
    path = a_journaled_text_directory(tmp_path)
    named(path, "../../escape")
    index, messages = loaded_with_warnings(path)
    assert index.recovery["read_only"] is False
    assert messages == []
    assert len(index) == 12
    added = index.add({"id": "new", "vector": [0.5] * index.dim, "text": "fresh words"})
    assert added.is_success(), added.errors
    before = files_of(tmp_path)
    copy = tmp_path / "new" / "copy.zdb"
    for write in (lambda: index.checkpoint(), lambda: index.save(str(path)),
                  lambda: index.backup(str(copy))):
        with pytest.raises(RuntimeError) as refusal:
            write()
        assert str(refusal.value) == LEADS_OUTSIDE
    assert files_of(tmp_path) == before
    assert not (tmp_path / "new").exists()


def test_a_repair_at_5_0_0_whose_sparse_space_name_leads_outside_it_opens_read_only(tmp_path):
    """A repair takes a checkpoint, which would put the space's files
    outside the directory, so a repair of a directory at 5.0.0 whose sparse
    space name leads outside it opens read only before anything is written:
    nothing is set aside, nothing on disk changes, and every change,
    checkpoint() and save is refused in the refusal's words."""
    path = a_journaled_text_directory(tmp_path)
    named(path, "../../escape")
    damage_segment(path)
    before = files_of(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = VectorDatabase().load(str(path), repair=True)
    recovery = index.recovery
    assert recovery["read_only"] is True
    assert recovery["read_only_reason"] == LEADS_OUTSIDE
    assert recovery["damage"] is not None and recovery["repair"]["quarantine"] is None
    [message] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert LEADS_OUTSIDE in message, message
    for change in (lambda: index.checkpoint(), lambda: index.save(str(path)),
                   lambda: index.backup(str(tmp_path / "copy.zdb"))):
        with pytest.raises(RuntimeError) as refusal:
            change()
        assert LEADS_OUTSIDE in str(refusal.value)
    del index
    gc.collect()
    assert files_of(tmp_path) == before


@pytest.mark.parametrize("space", ["../inside", "a/../../inside"])
def test_a_directory_whose_sparse_space_name_stays_inside_it_saves(tmp_path, space):
    """A directory whose sparse space carries a name that is not one folder
    name and stays inside the directory opens and saves, its space's files
    where that name puts them inside the copy."""
    path = a_text_directory(tmp_path)
    named(path, space)
    index = VectorDatabase().load(str(path))
    copy = tmp_path / "copy.zdb"
    index.save(str(copy))
    postings = Path(os.path.normpath(copy / f"spaces/{space}/postings.zdbsparse"))
    assert postings.is_file() and copy in postings.parents
    assert len(VectorDatabase().load(str(copy))) == 6
