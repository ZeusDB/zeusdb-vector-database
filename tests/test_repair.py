"""A journal whose own history is broken, from Python.

`load(path, repair=True)`, the warning it raises, what `index.recovery`
reports of it, the refusal a load without it gives, and the arguments it is
refused beside. The engine's own tests hold each class of damage, a record
that will not apply, the kill points inside a repair and the bytes it sets
aside; what is here is the surface a caller reaches.
"""

import gc
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from helpers import frame, repair_manifest, unframe
from zeusdb_vector_database import VectorDatabase

DIM = 8
SEGMENT_HEADER_BYTES = 128
CALL = 4
FIXTURES = Path(__file__).parent / "fixtures" / "formats"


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


def journal_of(path):
    return path.parent / (path.name + ".zdbjournal")


def journaled(tmp_path, calls=5):
    """A journaled directory holding `calls` calls of four records each in
    its journal, with the index that wrote it let go."""
    index = build()
    path = tmp_path / "damaged.zdb"
    index.journal_to(str(path))
    for call in range(calls):
        add(index, CALL * call, CALL * call + CALL)
    del index
    gc.collect()
    return path


def damage(path):
    """Flip one byte a third of the way into the journal's segment, inside a
    record with whole records after it, so the journal holds a corrupt
    middle."""
    (segment,) = [p for p in journal_of(path).iterdir() if p.is_file()]
    data = bytearray(segment.read_bytes())
    data[SEGMENT_HEADER_BYTES + (len(data) - SEGMENT_HEADER_BYTES) // 3] ^= 0x40
    segment.write_bytes(bytes(data))


def test_a_damaged_journal_is_refused_naming_repair(tmp_path):
    path = journaled(tmp_path)
    damage(path)
    with pytest.raises(RuntimeError, match="repair=True"):
        VectorDatabase().load(str(path))


def test_repair_keeps_every_call_before_the_damage_and_says_so(tmp_path):
    path = journaled(tmp_path)
    damage(path)
    with pytest.warns(RuntimeWarning, match="set aside"):
        index = VectorDatabase().load(str(path), repair=True)

    recovery = index.recovery
    assert recovery["checkpoint_taken"] == "repair"
    assert recovery["damage"]["kind"] == "corrupt"
    assert recovery["damage"]["segment"].endswith(".zdbseg")
    assert isinstance(recovery["damage"]["detail"], str)
    repair = recovery["repair"]
    assert sorted(repair) == [
        "bytes_discarded", "discarded_from", "kept_through", "quarantine", "records_discarded",
    ]
    assert repair["kept_through"] == repair["discarded_from"] - 1
    assert repair["records_discarded"] > 0
    assert repair["bytes_discarded"] > 0
    assert 0 < len(index) < 5 * CALL
    assert len(index) % CALL == 0, "whole calls are kept"
    assert repair["discarded_from"] == len(index) // CALL * (CALL + 1) + 1

    folder = Path(repair["quarantine"])
    assert folder.parent == journal_of(path) / "quarantine"
    assert folder.name.endswith(f"-{repair['discarded_from']}")
    assert ":" not in folder.name
    assert not (folder / "UNSEALED").exists()
    report = json.loads((folder / "repair.json").read_text(encoding="utf-8"))
    assert report["cut"]["sequence"] == repair["discarded_from"]
    assert report["records_discarded"] == repair["records_discarded"]
    aside = sum(p.stat().st_size for p in folder.iterdir() if p.name != "repair.json")
    assert aside == repair["bytes_discarded"]

    kept = len(index)
    del index
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = VectorDatabase().load(str(path))
    assert len(again) == kept
    assert again.recovery["damage"] is None
    assert again.recovery["repair"] is None


def test_a_load_after_a_repair_that_stopped_names_what_it_set_aside(tmp_path):
    """A repair that stopped after its save, before it marked its folder as
    finished, leaves every call that it kept. The next load() gives the
    repair's own RuntimeWarning, with the folder and the call that finishes
    the repair, and load(repair=True) finishes it."""
    path = journaled(tmp_path)
    damage(path)
    with pytest.warns(RuntimeWarning, match="set aside") as warned:
        index = VectorDatabase().load(str(path), repair=True)
    kept = len(index)
    folder = Path(index.recovery["repair"]["quarantine"])
    [said] = [str(w.message).split(" set aside in ")[0] for w in warned]
    del index
    gc.collect()
    (folder / "UNSEALED").write_bytes(b"")
    for repair, ending in ((False, "load(repair=True) finishes that repair."),
                           (True, "This load finished that repair.")):
        with pytest.warns(RuntimeWarning) as warned:
            index = VectorDatabase().load(str(path), repair=repair)
        assert [str(w.message) for w in warned] == [
            f"{said} set aside in {folder} by a repair that stopped before it finished. {ending}"]
        assert len(index) == kept
        assert (folder / "UNSEALED").exists() is not repair
        del index
        gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(VectorDatabase().load(str(path))) == kept


def test_a_stale_segment_whose_header_does_not_read_is_set_aside_alone(tmp_path):
    """A segment a checkpoint deleted, put back as a crash inside that
    deletion leaves it, with its header damaged: named at or below the
    checkpoint's sequence, it is stale by its name. A load refuses naming
    repair=True, and a repair sets that segment aside whole and keeps every
    record."""
    index = build()
    path = tmp_path / "stale.zdb"
    index.journal_to(str(path))
    add(index, 0, 8)
    (first,) = [p for p in journal_of(path).iterdir() if p.is_file()]
    stale = bytearray(first.read_bytes())
    index.checkpoint()
    add(index, 8, 12)
    del index
    gc.collect()
    assert not first.exists()
    stale[40] ^= 0x40
    first.write_bytes(bytes(stale))

    with pytest.raises(RuntimeError, match="repair=True"):
        VectorDatabase().load(str(path))
    with pytest.warns(RuntimeWarning, match="set aside"):
        index = VectorDatabase().load(str(path), repair=True)
    assert len(index) == 12
    recovery = index.recovery
    assert recovery["checkpoint_taken"] == "repair"
    assert recovery["damage"]["kind"] == "header"
    repair = recovery["repair"]
    assert repair["discarded_from"] is None
    assert repair["records_discarded"] == 0
    assert repair["bytes_discarded"] == len(stale)
    assert (Path(repair["quarantine"]) / first.name).read_bytes() == bytes(stale)
    assert not first.exists()


def test_repair_of_an_undamaged_journal_is_a_plain_load(tmp_path):
    path = journaled(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        index = VectorDatabase().load(str(path), repair=True)
    assert len(index) == 5 * CALL
    assert index.recovery["repair"] is None
    assert index.recovery["damage"] is None
    assert index.recovery["checkpoint_taken"] is None
    assert not (journal_of(path) / "quarantine").exists()


def test_repair_of_a_directory_with_no_journal_is_a_plain_load(tmp_path):
    path = tmp_path / "plain.zdb"
    build(5).save(str(path))
    index = VectorDatabase().load(str(path), repair=True)
    assert len(index) == 5
    assert index.recovery["journaled"] is False
    assert index.recovery["repair"] is None


def test_repair_takes_a_durability(tmp_path):
    path = journaled(tmp_path)
    damage(path)
    with pytest.warns(RuntimeWarning):
        index = VectorDatabase().load(str(path), repair=True, durability="none")
    assert index.get_stats()["journal_durability"] == "none"


def test_repair_is_refused_beside_checkpoint_only(tmp_path):
    path = journaled(tmp_path)
    with pytest.raises(ValueError, match="checkpoint_only"):
        VectorDatabase().load(str(path), checkpoint_only=True, repair=True)


def the_repair(record, at):
    """The sentence a plain load's refusal ends with, naming the record a
    repair keeps every record before and the byte it cuts at."""
    return (f" Restore the journal from a copy, or load the directory with repair=True, which "
            f"keeps every record before record {record}, cuts the journal at byte {at} of the "
            f"file holding that record, and sets aside record {record} and every record after "
            f"it in the journal's quarantine folder.")


def test_a_plain_load_names_the_repair_for_a_live_segment_whose_header_does_not_read(tmp_path):
    """The refusal of a live segment whose header does not read names
    repair=True, the record the repair keeps every record before and the
    byte it cuts at, and the repair then sets the segment aside there."""
    path = journaled(tmp_path, calls=1)
    (segment,) = [p for p in journal_of(path).iterdir() if p.is_file()]
    data = bytearray(segment.read_bytes())
    data[40] ^= 0x40
    segment.write_bytes(bytes(data))

    with pytest.raises(RuntimeError) as refusal:
        VectorDatabase().load(str(path))
    assert str(refusal.value).endswith(the_repair(1, 0)), str(refusal.value)
    with pytest.warns(RuntimeWarning, match="set aside"):
        index = VectorDatabase().load(str(path), repair=True)
    assert index.recovery["damage"]["kind"] == "header"
    repair = index.recovery["repair"]
    assert (repair["kept_through"], repair["discarded_from"]) == (0, 1)
    assert repair["bytes_discarded"] == len(data)
    assert len(index) == 0


def test_a_repair_sets_aside_a_version_1_journal_whose_header_does_not_read(tmp_path):
    """A journal of format version 1 whose header does not read is refused by
    a plain load naming repair=True, and a repair sets the file aside whole,
    replays nothing, and writes the directory at 5.0.0 holding the records
    of its checkpoint, which a later load opens plainly."""
    shutil.copytree(FIXTURES / "v3.0.0-journaled", tmp_path / "v3")
    path = tmp_path / "v3" / "journaled.zdb"
    wal = path.parent / (path.name + ".zdbwal")
    data = bytearray(wal.read_bytes())
    data[20] ^= 0x01
    wal.write_bytes(bytes(data))

    with pytest.raises(RuntimeError) as refusal:
        VectorDatabase().load(str(path))
    assert str(refusal.value).endswith(the_repair(1, 0)), str(refusal.value)
    with pytest.warns(RuntimeWarning, match="set aside"):
        index = VectorDatabase().load(str(path), repair=True)
    assert len(index) == 120
    recovery = index.recovery
    assert recovery["damage"]["kind"] == "header"
    repair = recovery["repair"]
    assert (repair["kept_through"], repair["discarded_from"]) == (0, 1)
    assert repair["records_discarded"] == 72
    assert repair["bytes_discarded"] == len(data)
    assert not wal.exists()
    del index
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = VectorDatabase().load(str(path))
    assert len(again) == 120
    assert again.recovery["damage"] is None


def _terms_of(payload):
    """The terms the payload of a term dictionary holds, in id order."""
    terms, at = [], 4
    for _ in range(int.from_bytes(payload[:4], "little")):
        length = int.from_bytes(payload[at:at + 4], "little")
        terms.append(payload[at + 4:at + 4 + length].decode("utf-8"))
        at += 4 + length
    return terms


def _payload_of(terms):
    """The payload of a term dictionary holding `terms` in id order."""
    encoded = [term.encode("utf-8") for term in terms]
    return len(encoded).to_bytes(4, "little") + b"".join(
        len(term).to_bytes(4, "little") + term for term in encoded)


def test_a_repair_of_a_version_1_journal_whose_header_does_not_read_finds_a_saved_term_in_any_case(
        tmp_path):
    """A repair of a directory below 5.0.0 whose journal of format version 1
    has a header that does not read reads each term its text space holds
    with a titlecase letter and no uppercase one as the built-in tokenizer
    hands it over, before it writes anything, as every other load does. A
    query in any case finds the records under such a term in the same
    session, with those under its lowercase form where the space holds both,
    and the upgrade writes the dictionary with such a term held alone keyed
    by its lowercase form."""
    def found(index, text):
        return {hit["id"] for hit in index.query(arms=[{"text": text}], top_k=200)}

    name = "v4.0.0-journaled-text"
    shutil.copytree(FIXTURES / name, tmp_path / "saved")
    saved = VectorDatabase().load(str(tmp_path / "saved" / "journaled.zdb"), checkpoint_only=True)
    under = {term: found(saved, term) for term in ("alpha", "beta", "delta")}
    assert all(under.values()) and under["beta"] != under["delta"], under
    del saved
    gc.collect()

    shutil.copytree(FIXTURES / name, tmp_path / "titlecase")
    path = tmp_path / "titlecase" / "journaled.zdb"
    dictionary = path / "spaces" / "text" / "terms.zdbdict"
    kind, entries, payload = unframe(dictionary.read_bytes())
    renamed = {"alpha": "ǅalpha", "beta": "ǅx", "delta": "ǆx"}
    terms = [renamed.get(term, term) for term in _terms_of(payload)]
    dictionary.write_bytes(frame(kind, entries, _payload_of(terms)))
    repair_manifest(path, "spaces/text/terms.zdbdict")
    wal = path.parent / (path.name + ".zdbwal")
    data = bytearray(wal.read_bytes())
    data[20] ^= 0x01
    wal.write_bytes(bytes(data))

    with pytest.warns(RuntimeWarning, match="set aside"):
        index = VectorDatabase().load(str(path), repair=True)
    assert index.recovery["damage"]["kind"] == "header"
    for text in ("ǅalpha", "ǆalpha", "ǄALPHA"):
        assert found(index, text) == under["alpha"], text
    for text in ("ǅx", "ǆx", "Ǆx"):
        assert found(index, text) == under["beta"] | under["delta"], text
    del index
    gc.collect()
    assert _terms_of(unframe(dictionary.read_bytes())[2]) == ["ǆalpha", *terms[1:]]
