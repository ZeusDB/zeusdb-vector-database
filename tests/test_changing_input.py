"""A call reads what the caller gave as it was when the call came to it.

Reading a value can run the value's own code, as `__index__` does, and that
code can change the dict, the list or the array the call is reading. A value
that does so in one thread stands here for a second thread that does. The call
goes on with what it read, and the index answers the next call. A sequence of
a length that memory does not hold is refused, and the index answers after it.
"""

import json
from collections import OrderedDict

import numpy as np
import pytest
from zeusdb_vector_database import VectorDatabase


class Runs:
    """The integer 1, which runs `act` each time a call reads it."""

    def __init__(self, act):
        self.act = act

    def __index__(self):
        self.act()
        return 1


class EqualOnce(str):
    """A key that equals its own text the first time alone."""

    __hash__ = str.__hash__

    def __eq__(self, other):
        first, self.met = not getattr(self, "met", False), True
        return first and str.__eq__(self, other)


class Shows(dict):
    """A dict whose own methods give no entry that it stores."""

    def keys(self):
        return []

    def __iter__(self):
        return iter(self.keys())

    def __getitem__(self, key):
        raise KeyError(key)


ENTRIES = {"first": 1, "second": 1, "third": 3}
CHANGES = {
    "a key added": lambda held: held.update(added=1),
    "a key replaced": lambda held: held.update(added=held.pop(next(iter(held)))),
}


def changing(change, entries=ENTRIES, key="second"):
    """A dict of `entries` that `change` changes when the 1 under `key` is read."""
    held = dict(entries)
    held[key] = Runs(lambda: change(held))
    return held


def build(**options):
    """An index of one record, `a`, that a filter of `ENTRIES` selects."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10, **options)
    metadata = dict(ENTRIES, other=0)
    assert index.add({"id": "a", "vector": [1.0, 2.0], "metadata": metadata}).is_success()
    return index


def stored(index, data):
    """The metadata that `b` holds once `data` is added."""
    assert index.add(data).is_success()
    return index.get_records("b")[0]["metadata"]


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("call,expected", [
    pytest.param(
        lambda index, held: stored(index, {"id": "b", "vector": [1, 2], "metadata": held}),
        ENTRIES, id="add a record"),
    pytest.param(
        lambda index, held: stored(index, [{"id": "b", "vector": [1, 2], "metadata": held}]),
        ENTRIES, id="add a list"),
    pytest.param(
        lambda index, held: stored(index, {"ids": ["b"], "vectors": [[1, 2]], "metadatas": [held]}),
        ENTRIES, id="add a batch"),
    pytest.param(
        lambda index, held: stored(index, {"id": "b", "vector": [1, 2], "metadata": {"in": held}}),
        {"in": ENTRIES}, id="add a nested dict"),
    pytest.param(
        lambda index, held: (index.update_metadata("a", held), index.get_records("a")[0]["metadata"]),
        (True, ENTRIES), id="update_metadata"),
    pytest.param(
        lambda index, held: [hit["id"] for hit in index.search([1, 2], filter=held)],
        ["a"], id="search"),
    pytest.param(
        lambda index, held: [hit["id"] for hit in index.query([{"vector": [1, 2]}], filter=held)],
        ["a"], id="query"),
    pytest.param(
        lambda index, held: index.explain([{"vector": [1, 2]}], filter=held)["admit"]["admitted"],
        1, id="explain"),
    pytest.param(lambda index, held: index.count(held), 1, id="count"),
    pytest.param(lambda index, held: index.delete(where=held), 1, id="delete"),
    pytest.param(lambda index, held: index.remove_where(held), 1, id="remove_where"),
])
def test_a_call_goes_on_with_a_dict_as_it_was(call, expected, change):
    index = build()
    assert call(index, changing(CHANGES[change])) == expected
    assert index.count() == len(index)


@pytest.mark.parametrize("change", CHANGES)
def test_a_field_is_compared_by_its_operators_as_they_were(change):
    index = build()
    operators = changing(CHANGES[change], {"gte": 0, "lte": 1, "ne": 5}, "lte")
    assert index.count({"second": operators}) == 1


@pytest.mark.parametrize("change", CHANGES)
def test_create_declares_a_weighting_as_it_was(change, tmp_path):
    weighting = changing(CHANGES[change], {"type": "bm25", "k1": 1, "b": 0.5}, "k1")
    build(sparse={"weighting": weighting}).save(str(tmp_path / "index"))
    config = json.loads((tmp_path / "index" / "config.json").read_text(encoding="utf-8"))
    assert config["spaces"][0]["index"]["weighting"] == {"type": "bm25", "k1": 1.0, "b": 0.5}


def test_an_arm_is_read_by_a_key_that_was_equal_when_it_was_looked_up():
    index = build()
    assert [hit["id"] for hit in index.query([{EqualOnce("vector"): [1, 2]}])] == ["a"]


@pytest.mark.parametrize("call,expected", [
    pytest.param(
        lambda index: stored(index, Shows(id="b", vector=[1, 2], metadata=Shows(ENTRIES))),
        ENTRIES, id="a record"),
    pytest.param(
        lambda index: stored(index, Shows(ids=["b"], vectors=[[1, 2]], metadatas=[ENTRIES])),
        ENTRIES, id="a batch"),
    pytest.param(
        lambda index: [hit["id"] for hit in index.query([Shows(vector=[1, 2])], filter=Shows(other=0))],
        ["a"], id="an arm and a filter"),
    pytest.param(
        lambda index: build(sparse=Shows(name="stored")).get_stats()["sparse_space"],
        "stored", id="sparse"),
    pytest.param(
        lambda index: build(sparse={"weighting": Shows(type="dot")}).get_stats()["sparse_weighting"],
        "dot", id="a weighting"),
])
def test_a_dict_of_another_class_is_read_by_the_entries_it_stores(call, expected):
    assert call(build()) == expected


def test_a_dict_that_a_setting_does_not_take_is_refused_by_its_own_class():
    with pytest.raises(ValueError) as refused:
        build(sparse={"unlink": OrderedDict()})
    assert str(refused.value) == "sparse['unlink'] must be 'lazy', 'strand' or 'eager', got OrderedDict"


def test_a_list_of_values_is_read_as_it_was():
    index = build()
    held = []
    held[:] = [Runs(held.clear), 2, 3]
    assert stored(index, {"id": "b", "vector": [1, 2], "metadata": {"tags": held}}) == {"tags": [1, 2, 3]}


@pytest.mark.parametrize("emptied", ["ids", "vectors", "metadatas", "texts"])
def test_add_reads_the_lists_of_a_batch_as_they_were(emptied):
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10, sparse={"tokenizer": "simple"})
    batch = {"ids": ["a", "b"], "vectors": [[1, 2], [3, 4]], "texts": ["one", "two"]}
    batch["metadatas"] = [{"n": Runs(lambda: batch[emptied].clear())}, {"n": 2}]
    result = index.add(batch)
    assert (result.ids, result.errors) == (["a", "b"], [])
    held = [(record["vector"], record["metadata"]) for record in index.get_records(["a", "b"])]
    assert held == [([1.0, 2.0], {"n": 1}), ([3.0, 4.0], {"n": 2})]
    assert index.get_stats()["sparse_records"] == "2"


def test_add_reads_a_list_of_records_as_it_was():
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    records = [{"id": "a", "vector": [1, 2]}, {"id": "b", "vector": [3, 4]}]
    records[0]["metadata"] = {"n": Runs(records.clear)}
    assert index.add(records).ids == ["a", "b"]


def test_add_stores_the_rows_of_an_array_as_they_were():
    """A row that a later value's code fills with NaN is stored as it was."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    rows = np.ones((2, 2), dtype=np.float32)
    metadatas = [{"n": Runs(lambda: rows.fill(np.nan))}, None]
    assert index.add({"ids": ["a", "b"], "vectors": rows, "metadatas": metadatas}).is_success()
    assert [record["vector"] for record in index.get_records(["a", "b"])] == [[1.0, 1.0], [1.0, 1.0]]


# A length that no address space holds, so no room is asked for.
LONG = range(2**62)
NO_ROOM = f"there is no room for the {2**62} items of the sequence"
NO_VECTOR = ("search expected 'vector' to be a list of numbers, a list of vectors or an array of one or two "
             "dimensions, got a list whose item 0 is range")


@pytest.mark.parametrize("call,error,words", [
    (lambda index: index.search(LONG), MemoryError, NO_ROOM),
    (lambda index: index.search([LONG]), TypeError, NO_VECTOR),
    (lambda index: index.query([{"vector": LONG}]), MemoryError, NO_ROOM),
    (lambda index: index.query(LONG), TypeError, "arms must be a list of dicts, one per arm, got range"),
    (lambda index: index.remove_points(LONG), MemoryError, NO_ROOM),
    (lambda index: index.delete(LONG), TypeError, "delete(ids=) expects a string or a list of strings"),
    (lambda index: index.get_records(LONG), TypeError, "Expected a string or a list of strings for ID(s)"),
], ids=["search", "search a batch", "query", "query arms", "remove_points", "delete", "get_records"])
def test_a_sequence_longer_than_memory_is_refused(call, error, words):
    index = build()
    with pytest.raises(error) as refused:
        call(index)
    assert str(refused.value) == words
    assert index.count() == 1


def test_add_refuses_a_vector_longer_than_memory_by_record():
    index = build()
    result = index.add([{"id": "b", "vector": LONG}, {"id": "c", "vector": [3, 4]}])
    assert result.ids == ["c"]
    assert result.errors == [f"Vector b: Vector extraction error: MemoryError: {NO_ROOM}"]
