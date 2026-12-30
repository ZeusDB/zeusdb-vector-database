"""Vector insertion across the five input formats, overwrite, and add error handling."""

import array
import collections
import datetime
import decimal
import fractions
import gc
import inspect
import math
import numbers
import warnings

import numpy as np
import pytest
from zeusdb_vector_database import VectorDatabase
from helpers import (NOT_REAL, NUMPY_COMPLEX, as_python_complex_is, assert_vectors_close,
                     layouts, not_real, vector_layouts)

# ------------------------------------------------------------
# Test 3: Format 1 - Single Object
# ------------------------------------------------------------
def test_add_format_1_single_object():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)
    
    # Format 1: Single Object
    add_result = index.add({
        "id": "doc1",
        "values": [0.1, 0.2],
        "metadata": {"text": "hello"}
    })
    
    # Verify AddResult properties
    assert add_result.total_inserted == 1
    assert add_result.total_errors == 0
    assert add_result.is_success()
    assert "1 inserted" in add_result.summary()
    assert "0 errors" in add_result.summary()
    assert add_result.vector_shape == (1, 2)
    assert len(add_result.errors) == 0
    
    # Verify the record was added correctly
    records = index.get_records("doc1")
    assert len(records) == 1
    assert records[0]["id"] == "doc1"
    assert records[0]["metadata"]["text"] == "hello"
    
    # Account for cosine normalization
    assert_vectors_close(records[0]["vector"], [0.1, 0.2], space="cosine")

# ------------------------------------------------------------
# Test 4: Format 2 - List of Objects
# ------------------------------------------------------------
def test_add_format_2_list_of_objects():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)
    
    # Format 2: List of Objects
    add_result = index.add([
        {"id": "doc1", "values": [0.1, 0.2], "metadata": {"text": "hello"}},
        {"id": "doc2", "values": [0.3, 0.4], "metadata": {"text": "world"}}
    ])
    
    # Verify AddResult properties
    assert add_result.total_inserted == 2
    assert add_result.total_errors == 0
    assert add_result.is_success()
    assert "2 inserted" in add_result.summary()
    assert "0 errors" in add_result.summary()
    assert add_result.vector_shape == (2, 2)
    assert len(add_result.errors) == 0
    
    # Verify both records were added correctly
    records = index.get_records(["doc1", "doc2"])
    assert len(records) == 2
    
    # Check first record
    doc1 = next(r for r in records if r["id"] == "doc1")
    assert doc1["metadata"]["text"] == "hello"
    # Account for cosine normalization
    assert_vectors_close(doc1["vector"], [0.1, 0.2], space="cosine")
    
    # Check second record
    doc2 = next(r for r in records if r["id"] == "doc2")
    assert doc2["metadata"]["text"] == "world"
    # Account for cosine normalization
    assert_vectors_close(doc2["vector"], [0.3, 0.4], space="cosine")

# ------------------------------------------------------------
# Test 5: Format 3 - Separate Arrays (Python lists)
# ------------------------------------------------------------
def test_add_format_3_separate_arrays_lists():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)
    
    # Format 3: Separate Arrays with Python lists
    add_result = index.add({
        "ids": ["doc1", "doc2"],
        "embeddings": [[0.1, 0.2], [0.3, 0.4]],
        "metadatas": [{"text": "hello"}, {"text": "world"}]
    })
    
    # Verify AddResult properties
    assert add_result.total_inserted == 2
    assert add_result.total_errors == 0
    assert add_result.is_success()
    assert add_result.vector_shape == (2, 2)
    assert len(add_result.errors) == 0
    
    # The repr writes the shape as Python writes the tuple it is.
    assert repr(add_result) == "AddResult(inserted=2, errors=0, shape=(2, 2))"
    
    # Verify records were added correctly
    records = index.get_records(["doc1", "doc2"])
    assert len(records) == 2

# ------------------------------------------------------------
# Test 6: Format 4 - List of Objects with NumPy Arrays
# ------------------------------------------------------------
def test_add_format_4_list_with_numpy():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4, expected_size=10)
    
    # Format 4: List of Objects with NumPy arrays
    data = [
        {"id": "doc2", "values": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), "metadata": {"type": "blog"}},
        {"id": "doc3", "values": np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32), "metadata": {"type": "news"}},
    ]
    
    result = index.add(data)
    
    # Verify AddResult properties
    assert result.total_inserted == 2
    assert result.total_errors == 0
    assert result.is_success()
    assert "2 inserted" in result.summary()
    assert "0 errors" in result.summary()
    assert result.vector_shape == (2, 4)
    
    # Verify records were added correctly
    records = index.get_records(["doc2", "doc3"])
    assert len(records) == 2
    
    # Check that NumPy arrays were converted properly
    doc2 = next(r for r in records if r["id"] == "doc2")
    assert doc2["metadata"]["type"] == "blog"
    # Account for cosine normalization
    assert_vectors_close(doc2["vector"], [0.1, 0.2, 0.3, 0.4], space="cosine")
    
    doc3 = next(r for r in records if r["id"] == "doc3")
    assert doc3["metadata"]["type"] == "news"
    # Account for cosine normalization
    assert_vectors_close(doc3["vector"], [0.5, 0.6, 0.7, 0.8], space="cosine")

# ------------------------------------------------------------
# Test 7: Format 5 - Separate Arrays with NumPy (High Performance)
# ------------------------------------------------------------
def test_add_format_5_separate_arrays_numpy():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)
    
    # Format 5: Separate Arrays with NumPy (most performant)
    add_result = index.add({
        "ids": ["doc1", "doc2"],
        "embeddings": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        "metadatas": [{"text": "hello"}, {"text": "world"}]
    })
    
    # Verify AddResult properties
    assert add_result.total_inserted == 2
    assert add_result.total_errors == 0
    assert add_result.is_success()
    assert add_result.vector_shape == (2, 2)
    
    # Verify repr format matches expected
    repr_str = repr(add_result)
    assert "inserted=2" in repr_str
    assert "errors=0" in repr_str
    assert "(2, 2)" in repr_str
    
    # Verify records were added correctly
    records = index.get_records(["doc1", "doc2"])
    assert len(records) == 2
    
    # Verify NumPy data was processed correctly
    doc1 = next(r for r in records if r["id"] == "doc1")
    assert doc1["metadata"]["text"] == "hello"
    # Account for cosine normalization
    assert_vectors_close(doc1["vector"], [0.1, 0.2], space="cosine")
    
    doc2 = next(r for r in records if r["id"] == "doc2")
    assert doc2["metadata"]["text"] == "world"
    # Account for cosine normalization
    assert_vectors_close(doc2["vector"], [0.3, 0.4], space="cosine")

# ------------------------------------------------------------
# Test 8: Large Scale NumPy Performance Test
# ------------------------------------------------------------
def test_add_large_scale_numpy_performance():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=128, expected_size=1000)
    
    # Create large batch using NumPy for performance
    batch_size = 500
    ids = [f"doc_{i}" for i in range(batch_size)]
    vectors = np.random.rand(batch_size, 128).astype(np.float32)
    metadatas = [{"batch": "large", "index": str(i)} for i in range(batch_size)]
    
    # Format 5: Large scale separate arrays with NumPy
    result = index.add({
        "ids": ids,
        "embeddings": vectors,  # NumPy 2D array for efficiency
        "metadatas": metadatas
    })
    
    # Verify large batch results
    assert result.total_inserted == batch_size
    assert result.total_errors == 0
    assert result.is_success()
    assert result.vector_shape == (batch_size, 128)
    
    # Verify search functionality works with large dataset
    query = np.random.rand(128).tolist()
    results = index.search(query, top_k=5)
    assert len(results) == 5
    
    # Test filtered search on large dataset
    filtered_results = index.search(query, filter={"batch": "large"}, top_k=10)
    assert len(filtered_results) == 10

# ------------------------------------------------------------
# Test 9: Mixed Format Error Handling
# ------------------------------------------------------------
def test_mixed_format_error_handling():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)
    
    # Test Format 2 with two valid records and one invalid record
    add_result = index.add([
        {"id": "valid1", "values": [0.1, 0.2], "metadata": {"status": "good"}},
        {"id": "invalid", "values": [0.1], "metadata": {"status": "bad"}},  # Wrong dimension
        {"id": "valid2", "values": [0.3, 0.4], "metadata": {"status": "good"}},
    ])
    
    # Verify partial success
    assert add_result.total_inserted == 2
    assert add_result.total_errors == 1
    assert not add_result.is_success()  # Has errors
    assert "2 inserted" in add_result.summary()
    assert "1 errors" in add_result.summary()
    assert len(add_result.errors) == 1
    assert "invalid" in add_result.errors[0]  # Error should mention the problematic ID
    
    # Verify valid records were still added
    records = index.get_records(["valid1", "valid2"])
    assert len(records) == 2

# ------------------------------------------------------------
# Test 23: Test overwrite functionality
# ------------------------------------------------------------
def test_overwrite_functionality():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=5)
    
    # Add initial record
    result1 = index.add({
        "id": "doc1", 
        "values": [0.1, 0.2], 
        "metadata": {"version": "v1"}
    })
    assert result1.is_success()
    
    # Verify initial record
    records = index.get_records("doc1", return_vector=False)
    assert records[0]["metadata"]["version"] == "v1"
    
    # Overwrite with new data
    result2 = index.add({
        "id": "doc1", 
        "values": [0.3, 0.4], 
        "metadata": {"version": "v2"}
    })
    assert result2.is_success()
    
    # Verify overwrite
    updated_records = index.get_records("doc1", return_vector=True)
    assert updated_records[0]["metadata"]["version"] == "v2"
    # Account for cosine normalization
    assert_vectors_close(updated_records[0]["vector"], [0.3, 0.4], space="cosine")

# ------------------------------------------------------------
# Test 56: overwrite=False against an id that already exists
# ------------------------------------------------------------
def test_add_overwrite_false_existing_id_reports_an_error():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=5)

    index.add({"id": "doc1", "values": [0.1, 0.2], "metadata": {"version": "v1"}})

    # The duplicate check refuses the record with a ValueError naming the id,
    # but add() catches every per record error and folds it into AddResult, so
    # nothing reaches the caller as an exception.
    result = index.add(
        {"id": "doc1", "values": [0.9, 0.9], "metadata": {"version": "v2"}},
        overwrite=False,
    )

    assert result.total_inserted == 0
    assert result.total_errors == 1
    assert not result.is_success()
    assert len(result.errors) == 1
    assert "doc1" in result.errors[0]
    assert "already exists" in result.errors[0]
    assert "ValueError" in result.errors[0]

    # vector_shape reports the input shape, not the inserted shape.
    assert result.vector_shape == (1, 2)

    # The stored record is untouched.
    assert int(index.get_stats()["total_vectors"]) == 1
    stored = index.get_records("doc1", return_vector=True)
    assert len(stored) == 1
    assert stored[0]["metadata"]["version"] == "v1"
    assert_vectors_close(stored[0]["vector"], [0.1, 0.2], space="cosine")

# ------------------------------------------------------------
# Test 57: overwrite=False against an id that does not exist
# ------------------------------------------------------------
def test_add_overwrite_false_new_id_inserts_normally():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=5)

    index.add({"id": "doc1", "values": [0.1, 0.2], "metadata": {"version": "v1"}})

    result = index.add(
        {"id": "doc2", "values": [0.3, 0.4], "metadata": {"version": "v1"}},
        overwrite=False,
    )

    assert result.total_inserted == 1
    assert result.total_errors == 0
    assert result.is_success()
    assert len(result.errors) == 0
    assert result.vector_shape == (1, 2)

    assert int(index.get_stats()["total_vectors"]) == 2
    assert index.contains("doc2")
    stored = index.get_records("doc2", return_vector=True)
    assert stored[0]["metadata"]["version"] == "v1"
    assert_vectors_close(stored[0]["vector"], [0.3, 0.4], space="cosine")

# ------------------------------------------------------------
# Test 58: overwrite=True passed explicitly
# ------------------------------------------------------------
def test_add_overwrite_true_replaces_without_duplicating():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=5)

    index.add({"id": "doc1", "values": [0.1, 0.2], "metadata": {"version": "v1"}})
    assert int(index.get_stats()["total_vectors"]) == 1

    result = index.add(
        {"id": "doc1", "values": [0.9, 0.1], "metadata": {"version": "v2"}},
        overwrite=True,
    )

    assert result.total_inserted == 1
    assert result.total_errors == 0
    assert result.is_success()

    # The existing record is removed before the new one is inserted, so the
    # count does not grow and the id resolves to exactly one record.
    assert int(index.get_stats()["total_vectors"]) == 1
    assert len(index.get_records("doc1", return_vector=False)) == 1
    assert len(index.list(number=10)) == 1

    stored = index.get_records("doc1", return_vector=True)
    assert stored[0]["metadata"]["version"] == "v2"
    assert_vectors_close(stored[0]["vector"], [0.9, 0.1], space="cosine")

# ------------------------------------------------------------
# Test 59: A mixed batch under overwrite=False
# ------------------------------------------------------------
def test_add_overwrite_false_mixed_batch_reports_per_record():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=10)

    index.add([
        {"id": "existing1", "values": [0.1, 0.2], "metadata": {"version": "v1"}},
        {"id": "existing2", "values": [0.3, 0.4], "metadata": {"version": "v1"}},
    ])

    # The batch is not rejected as a whole. Each record is attempted in turn
    # and the two collisions are reported through AddResult while the new
    # record is inserted.
    result = index.add([
        {"id": "existing1", "values": [0.5, 0.5], "metadata": {"version": "v2"}},
        {"id": "brand_new", "values": [0.6, 0.7], "metadata": {"version": "v1"}},
        {"id": "existing2", "values": [0.8, 0.9], "metadata": {"version": "v2"}},
    ], overwrite=False)

    assert result.total_inserted == 1
    assert result.total_errors == 2
    assert not result.is_success()
    assert len(result.errors) == 2
    assert "1 inserted" in result.summary()
    assert "2 errors" in result.summary()
    assert result.vector_shape == (3, 2)

    error_text = " ".join(result.errors)
    assert "existing1" in error_text
    assert "existing2" in error_text
    assert "brand_new" not in error_text

    # The new record landed and neither existing record was replaced.
    assert int(index.get_stats()["total_vectors"]) == 3
    assert index.contains("brand_new")
    assert index.get_records("existing1", return_vector=False)[0]["metadata"]["version"] == "v1"
    assert index.get_records("existing2", return_vector=False)[0]["metadata"]["version"] == "v1"

# ------------------------------------------------------------
# Test 60: Metadata is replaced rather than merged on overwrite
# ------------------------------------------------------------
def test_add_overwrite_replaces_metadata_wholesale():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=2, expected_size=5)

    index.add({
        "id": "doc1",
        "values": [0.1, 0.2],
        "metadata": {"version": "v1", "only_in_first": "kept?"},
    })

    # The record is removed and reinserted, so the second call decides the
    # whole metadata map. A key present only in the first call does not
    # survive, which makes add an overwrite rather than an upsert of fields.
    index.add({
        "id": "doc1",
        "values": [0.3, 0.4],
        "metadata": {"version": "v2", "only_in_second": "added"},
    })

    metadata = index.get_records("doc1", return_vector=False)[0]["metadata"]
    assert metadata == {"version": "v2", "only_in_second": "added"}
    assert "only_in_first" not in metadata

    # An overwrite carrying empty metadata clears the map entirely.
    index.add({"id": "doc1", "values": [0.5, 0.6], "metadata": {}})
    assert index.get_records("doc1", return_vector=False)[0]["metadata"] == {}

# ------------------------------------------------------------
# Test 93: vector_shape on a batch that contains errors
# ------------------------------------------------------------
def test_add_result_vector_shape_counts_errors():
    """vector_shape describes the input, not what was inserted.

    The Rust computes it as parsed records plus parse errors, so a batch that
    partly failed still reports its own length.
    """
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4, expected_size=10)

    result = index.add([
        {"id": "ok1", "values": [0.1, 0.2, 0.3, 0.4], "metadata": {}},
        {"id": "bad", "values": [0.1, 0.2], "metadata": {}},  # Wrong dimension
        {"id": "ok2", "values": [0.5, 0.6, 0.7, 0.8], "metadata": {}},
    ])

    assert result.total_inserted == 2
    assert result.total_errors == 1
    # Three rows, not two, and the second element is the index dimension rather
    # than the dimension of any input vector.
    assert result.vector_shape == (3, 4)
    assert "(3, 4)" in repr(result)

    # Every record failing still reports the input shape.
    all_bad = index.add([
        {"id": "bad1", "values": [0.1], "metadata": {}},
        {"id": "bad2", "values": [0.1, 0.2, 0.3, 0.4, 0.5], "metadata": {}},
    ])
    assert all_bad.total_inserted == 0
    assert all_bad.total_errors == 2
    assert all_bad.vector_shape == (2, 4)

    # An add carrying no records at all reports a zero row shape.
    empty = index.add([])
    assert empty.total_inserted == 0
    assert empty.total_errors == 0
    assert empty.vector_shape == (0, 4)
    assert empty.is_success()

# ------------------------------------------------------------
# Test 98: non-finite values are rejected on every add path
# ------------------------------------------------------------
def test_add_rejects_non_finite_values():
    """A NaN in the graph degrades every later query, not only its own.

    add holds a vector to finiteness on both NumPy branches, as on the list
    and dict paths. add reports per record for every other error, so it
    reports per record for this one too, and the surrounding good records are
    still inserted.
    """
    vdb = VectorDatabase()

    for bad in (float("nan"), float("inf"), float("-inf")):
        index = vdb.create("hnsw", dim=4, expected_size=10)

        # Bare NumPy array. Rows are named by position, since none carry an id.
        result = index.add(
            np.array(
                [[0.1, 0.2, 0.3, 0.4], [bad, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
                dtype=np.float32,
            )
        )
        assert result.total_inserted == 2
        assert result.total_errors == 1
        assert "Vector row_1" in result.errors[0]
        assert "invalid value at index 0" in result.errors[0]
        assert index.get_vector_count() == 2

        # NumPy inside a batch dict. The offending record is named by its id.
        index = vdb.create("hnsw", dim=4, expected_size=10)
        result = index.add({
            "vectors": np.array(
                [[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, bad]], dtype=np.float32
            ),
            "ids": ["good", "poisoned"],
            "metadatas": [{"n": 1}, {"n": 2}],
        })
        assert result.total_inserted == 1
        assert result.total_errors == 1
        assert "Vector poisoned" in result.errors[0]
        assert "invalid value at index 3" in result.errors[0]
        assert index.contains("good")
        assert not index.contains("poisoned")

        # The list and dict paths refuse a non-finite value too.
        index = vdb.create("hnsw", dim=4, expected_size=10)
        result = index.add([
            {"id": "ok", "values": [0.1, 0.2, 0.3, 0.4]},
            {"id": "bad", "values": [0.1, bad, 0.3, 0.4]},
        ])
        assert result.total_inserted == 1
        assert result.total_errors == 1
        assert "Vector bad" in result.errors[0]

        single = index.add({"id": "solo", "values": [bad, 0.2, 0.3, 0.4]})
        assert single.total_inserted == 0
        assert single.total_errors == 1


# ------------------------------------------------------------
# Test 99: a rejected NumPy row does not burn a generated id
# ------------------------------------------------------------
def test_rejected_numpy_row_keeps_generated_ids_contiguous():
    """A row that is never stored should not advance the id counter."""
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4, expected_size=10)

    result = index.add(
        np.array(
            [
                [0.1, 0.2, 0.3, 0.4],
                [float("nan"), 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
            ],
            dtype=np.float32,
        )
    )

    assert result.total_inserted == 2
    stored = sorted(record_id for record_id, _ in index.list(10))
    assert stored == ["vec_1", "vec_2"]


# ------------------------------------------------------------
# Test 100: a batch whose parallel arrays disagree in length raises
# ------------------------------------------------------------
def test_add_batch_length_disagreement_raises():
    """A batch whose ids and vectors differ in length raises.

    Three ids against two vectors, or two ids against three, raise ValueError
    naming both lengths and the short field, and nothing is inserted. Nothing
    can say which record the caller meant, so it raises rather than rejecting
    a record.
    """
    vdb = VectorDatabase()

    rows2 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    rows3 = rows2 + [[0.0, 0.0, 1.0, 0.0]]
    np2 = np.array(rows2, dtype=np.float32)
    np3 = np.array(rows3, dtype=np.float32)

    # Surplus ids, on both the list and the NumPy branch and under every
    # spelling of the vector key.
    for payload in (
        {"ids": ["c", "d", "e"], "embeddings": rows2},
        {"ids": ["c", "d", "e"], "embeddings": np2},
        {"ids": ["c", "d", "e"], "vectors": rows2},
        {"ids": ["c", "d", "e"], "vectors": np2},
        {"ids": ["c", "d", "e"], "values": rows2},
    ):
        index = vdb.create("hnsw", dim=4, expected_size=10)
        with pytest.raises(ValueError) as excinfo:
            index.add(payload)
        message = str(excinfo.value)
        # Both lengths and the short field are named.
        assert "3 entries under 'ids'" in message
        assert "2 under" in message
        assert "is the short one" in message
        # Nothing was inserted, so a caller can retry the whole call.
        assert len(index) == 0

    # Surplus vectors, where the short field is 'ids'.
    for payload in (
        {"ids": ["c", "d"], "embeddings": rows3},
        {"ids": ["c", "d"], "embeddings": np3},
    ):
        index = vdb.create("hnsw", dim=4, expected_size=10)
        with pytest.raises(ValueError) as excinfo:
            index.add(payload)
        assert "'ids' is the short one" in str(excinfo.value)
        assert len(index) == 0


# ------------------------------------------------------------
# Test 101: the metadata arrays are held to the same length rule
# ------------------------------------------------------------
def test_add_batch_metadata_length_disagreement_raises():
    """A metadatas list whose length differs from the vectors' raises.

    Both spellings are checked, and 'metadata' only where 'metadatas' is
    absent, which is exactly when the parsers read it.
    """
    vdb = VectorDatabase()

    rows3 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    np3 = np.array(rows3, dtype=np.float32)
    ids = ["c", "d", "e"]

    for rows in (rows3, np3):
        for key in ("metadatas", "metadata"):
            index = vdb.create("hnsw", dim=4, expected_size=10)
            with pytest.raises(ValueError) as excinfo:
                index.add({"ids": ids, "embeddings": rows, key: [{"a": 1}, {"a": 2}]})
            message = str(excinfo.value)
            assert f"2 entries under '{key}'" in message
            assert f"'{key}' is the short one" in message
            assert len(index) == 0

            # A surplus metadata entry is the same disagreement the other way.
            index = vdb.create("hnsw", dim=4, expected_size=10)
            with pytest.raises(ValueError):
                index.add({"ids": ids, "embeddings": rows,
                           key: [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}]})
            assert len(index) == 0

    # 'metadatas' wins where both are present, and the ignored 'metadata' is
    # not held to the rule, because no parser reads it in that case.
    index = vdb.create("hnsw", dim=4, expected_size=10)
    result = index.add({
        "ids": ids,
        "embeddings": np3,
        "metadatas": [{"a": 1}, {"a": 2}, {"a": 3}],
        "metadata": [{"b": 9}],
    })
    assert result.total_inserted == 3
    assert index.get_records("c", return_vector=False)[0]["metadata"] == {"a": 1}


# ------------------------------------------------------------
# Test 102: a parallel array that is not a list raises
# ------------------------------------------------------------
def test_add_batch_non_list_ids_raises():
    """A tuple or an ndarray of ids raises TypeError on both branches.

    Only a list keeps the pairing by position, so the list branch and the NumPy
    branch refuse any other sequence type whole, before any record takes an id.
    """
    vdb = VectorDatabase()

    rows3 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    np3 = np.array(rows3, dtype=np.float32)

    for rows in (rows3, np3):
        for ids in (("a", "b", "c"), np.array(["a", "b", "c"])):
            index = vdb.create("hnsw", dim=4, expected_size=10)
            with pytest.raises(TypeError) as excinfo:
                index.add({"ids": ids, "embeddings": rows})
            assert "'ids' to be a list" in str(excinfo.value)
            assert len(index) == 0


def test_a_batch_whose_ids_are_none_raises_type_error():
    """`ids` given as None is a parallel array that is not a list, so the
    batch raises TypeError naming the field before anything is inserted, on
    the list and the NumPy branch, in words that say leaving `ids` out gives
    every record a generated id."""
    rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    for vectors in (rows, np.array(rows, dtype=np.float32)):
        index = VectorDatabase().create("hnsw", dim=4, expected_size=10)
        with pytest.raises(TypeError) as excinfo:
            index.add({"ids": None, "embeddings": vectors})
        assert str(excinfo.value) == (
            "add expected 'ids' to be a list, got NoneType. A batch pairs 'ids' with "
            "'embeddings' by position and reads only a list that way, and with 'ids' left "
            "out every record takes a generated id.")
        assert len(index) == 0


# ------------------------------------------------------------
# Test 103: agreeing lengths and the other four input shapes are left alone
# ------------------------------------------------------------
def test_add_batch_length_rule_leaves_valid_input_alone():
    """The rule fires only on a disagreement, and only on the batch dict.

    The empty case, the ordinary case and the four shapes that carry no
    parallel arrays at all are left alone.
    """
    vdb = VectorDatabase()

    rows3 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    np3 = np.array(rows3, dtype=np.float32)
    ids = ["c", "d", "e"]

    # Equal lengths, both branches, with and without metadata.
    for rows in (rows3, np3):
        index = vdb.create("hnsw", dim=4, expected_size=10)
        assert index.add({"ids": ids, "embeddings": rows}).total_inserted == 3
        index = vdb.create("hnsw", dim=4, expected_size=10)
        result = index.add({"ids": ids, "embeddings": rows,
                            "metadatas": [{"a": 1}, {"a": 2}, {"a": 3}]})
        assert result.total_inserted == 3
        assert result.total_errors == 0

    # No ids at all is not a disagreement. Every record takes a generated id,
    # which is what a caller who omits them asked for.
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index.add({"embeddings": np3}).total_inserted == 3
    assert sorted(record_id for record_id, _ in index.list(10)) == ["vec_1", "vec_2", "vec_3"]

    # An empty batch agrees with itself at zero.
    index = vdb.create("hnsw", dim=4, expected_size=10)
    empty = index.add({"ids": [], "embeddings": []})
    assert empty.total_inserted == 0
    assert empty.total_errors == 0

    # A batch carrying no recognised vector field is a malformed call, and
    # raises before anything is inserted.
    index = vdb.create("hnsw", dim=4, expected_size=10)
    with pytest.raises(ValueError, match="Missing vector data"):
        index.add({"ids": ["a"], "junk": 1})
    assert len(index) == 0

    # The four shapes with no parallel arrays are untouched, including the
    # per-record rejection a bad vector still gets inside a list batch.
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index.add([{"id": "a", "values": rows3[0]},
                      {"id": "b", "values": rows3[1]}]).total_inserted == 2
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index.add(np3).total_inserted == 3
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index.add({"id": "a", "values": rows3[0], "metadata": {"x": 1}}).total_inserted == 1
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index.add(np.array(rows3[0], dtype=np.float32)).total_inserted == 1
    index = vdb.create("hnsw", dim=4, expected_size=10)
    mixed = index.add([{"id": "ok", "values": rows3[0]}, {"id": "bad", "values": [1.0, 2.0]}])
    assert mixed.total_inserted == 1
    assert mixed.total_errors == 1


# ------------------------------------------------------------
# An input of no format, a batch with no vectors and a batch of the wrong
# width raise before anything is inserted
# ------------------------------------------------------------
@pytest.mark.parametrize("data,type_name", [
    (123, "int"),
    ("not a vector", "str"),
    (b"bytes", "bytes"),
    (object(), "object"),
    ({1, 2, 3}, "set"),
])
def test_an_input_of_no_format_raises_type_error(data, type_name):
    """Every input `add` cannot read as one of its formats is refused whole,
    before anything is inserted, rather than reported as a record error."""
    index = VectorDatabase().create("hnsw", dim=4)
    with pytest.raises(TypeError) as raised:
        index.add(data)
    assert str(raised.value) == (
        "add() takes a record dict, a list of records, a dict of parallel arrays, a "
        f"two dimensional array or one vector, and got {type_name}"
    )
    assert len(index) == 0


def test_a_flat_list_of_numbers_is_refused_with_how_to_give_one_vector():
    """A list of numbers is one vector, which add() takes in a list of its
    own, so the refusal says so."""
    index = VectorDatabase().create("hnsw", dim=4)
    for vector, type_name in (
        ([0.1, 0.2, 0.3, 0.4], "float"),
        ([1, 2, 3, 4], "int"),
        (list(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)), "float32"),
    ):
        with pytest.raises(TypeError) as raised:
            index.add(vector)
        assert str(raised.value) == (
            "add() takes a list whose items are record dicts or vectors, and item 0 is "
            f"{type_name}. To add one vector, put it in a list of its own."
        )
        assert index.add([vector]).total_inserted == 1


def test_a_list_holding_an_item_that_is_no_record_raises_type_error():
    """A list holding an item that is neither a record nor a vector is refused
    whole, and nothing in it is parsed, so no record takes a generated id."""
    index = VectorDatabase().create("hnsw", dim=4)
    for data, position, type_name in (
        (["a", "b"], 0, "str"),
        ([[0.1, 0.2, 0.3, 0.4], None], 1, "NoneType"),
        ([[0.1, 0.2, 0.3, 0.4], 0.5], 1, "float"),
        ([{"id": "a", "values": [0.1, 0.2, 0.3, 0.4]}, "text"], 1, "str"),
    ):
        with pytest.raises(TypeError) as raised:
            index.add(data)
        assert str(raised.value) == (
            "add() takes a list whose items are record dicts or vectors, and item "
            f"{position} is {type_name}"
        )
    assert len(index) == 0
    assert index.add([[0.1, 0.2, 0.3, 0.4]]).ids == ["vec_1"]


@pytest.mark.parametrize("data", [
    {"ids": ["a", "b"], "metadatas": [{}, {}]},
    {"ids": ["a"], "vector": [0.1, 0.2, 0.3, 0.4]},
    {"id": "a", "metadata": {"k": 1}},
    {"text": "a cat"},
    {},
], ids=["batch", "batch-with-vector", "record", "record-without-id", "empty"])
def test_a_dict_with_no_vectors_raises_value_error_naming_the_keys_of_both_forms(data):
    """A dict that holds no vector is refused whole. The error names the keys
    a record and a batch hold their vectors under, since a dict without one
    can be meant as either."""
    index = VectorDatabase().create("hnsw", dim=4)
    with pytest.raises(ValueError) as raised:
        index.add(data)
    assert str(raised.value) == (
        "Missing vector data. A record holds its vector under 'vector' or 'values', and a "
        "batch holds its vectors under 'vectors', 'embeddings' or 'values'."
    )
    assert len(index) == 0


def test_a_two_dimensional_array_of_the_wrong_width_raises_value_error():
    """A whole array of the wrong width is a malformed batch, bare and under a
    batch key alike, of either float type."""
    index = VectorDatabase().create("hnsw", dim=2)
    for dtype in (np.float32, np.float64):
        with pytest.raises(ValueError) as raised:
            index.add(np.zeros((5, 3), dtype=dtype))
        assert str(raised.value) == "NumPy array must have shape (N, 2), got [5, 3]"
        with pytest.raises(ValueError) as raised:
            index.add({"ids": ["a", "b"], "embeddings": np.zeros((2, 4), dtype=dtype)})
        assert str(raised.value) == "NumPy array must have shape (N, 2), got [2, 4]"
    assert len(index) == 0


def test_a_batch_vector_field_of_the_wrong_type_raises():
    index = VectorDatabase().create("hnsw", dim=2)
    with pytest.raises(TypeError) as raised:
        index.add({"ids": ["a"], "vectors": ([0.1, 0.2],)})
    assert str(raised.value) == (
        "add expected 'vectors' to be a list of vectors or a two dimensional array of "
        "float32 or float64, got tuple"
    )
    with pytest.raises(ValueError, match="^values field must be a list in batch format$"):
        index.add({"ids": ["a"], "values": ([0.1, 0.2],)})
    assert len(index) == 0


@pytest.mark.parametrize("field", ["vectors", "embeddings"])
@pytest.mark.parametrize("array, given", [
    (np.ones((3, 2), dtype=np.float16), "2 dimensions and dtype float16"),
    (np.ones((3, 2), dtype=np.int64), "2 dimensions and dtype int64"),
    (np.ones((3, 2), dtype=object), "2 dimensions and dtype object"),
    (np.ones(6, dtype=np.float32), "1 dimension and dtype float32"),
    (np.ones((1, 3, 2), dtype=np.float64), "3 dimensions and dtype float64"),
], ids=["float16", "int64", "object", "one-dimension", "three-dimensions"])
def test_a_batch_array_that_add_does_not_read_is_named_by_its_dtype(field, array, given):
    """An array under `vectors` or `embeddings` that is not a two dimensional
    one of float32 or float64 raises TypeError naming its dimensions, its
    dtype and what the field takes, and the array converted to that goes
    in."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    with pytest.raises(TypeError) as raised:
        index.add({field: array})
    assert str(raised.value) == (
        f"add expected '{field}' to be a list of vectors or a two dimensional array of "
        f"float32 or float64, got an array of {given}")
    assert len(index) == 0
    assert index.add({field: array.astype(np.float32).reshape(3, 2)}).total_inserted == 3


# ------------------------------------------------------------
# A record dict with no id is one record
# ------------------------------------------------------------
@pytest.mark.parametrize("record,sparse", [
    ({"values": [0.1, 0.2], "metadata": {"k": "v"}}, None),
    ({"vector": [0.1, 0.2], "metadata": {"k": "v"}}, None),
    ({"values": [0.1, 0.2]}, None),
    ({"vector": [0.1, 0.2]}, None),
    ({"values": (0.1, 0.2)}, None),
    ({"values": np.array([0.1, 0.2], dtype=np.float32)}, None),
    ({"values": collections.deque([0.1, 0.2])}, None),
    ({"values": array.array("d", [0.1, 0.2])}, None),
    ({"values": collections.UserList([0.1, 0.2])}, None),
    ({"values": memoryview(array.array("d", [0.1, 0.2]))}, None),
    ({"values": range(1, 3)}, None),
    ({"values": bytes([1, 2])}, None),
    ({"values": [0.1, 0.2], "text": "the quick brown fox"}, {"tokenizer": "simple"}),
], ids=["values-and-metadata", "vector-and-metadata", "values", "vector", "a-tuple",
        "an-array", "a-deque", "an-array-array", "a-userlist", "a-memoryview", "a-range", "bytes",
        "values-and-text"])
def test_a_record_dict_with_no_id_is_one_record(record, sparse):
    """A dict that carries one vector, under `values` or under `vector`
    where it carries no `values`, and none of the keys only a batch carries,
    is one record, and with no `id` it takes a generated one, as it does in a
    list of records."""
    space = {} if sparse is None else {"sparse": sparse}
    alone = VectorDatabase().create("hnsw", dim=2, **space)
    listed = VectorDatabase().create("hnsw", dim=2, **space)
    added = alone.add(record)
    assert (added.ids, added.errors, added.vector_shape) == (["vec_1"], [], (1, 2))
    assert listed.add([record]).ids == ["vec_1"]
    assert alone.get_records("vec_1") == listed.get_records("vec_1")


def test_a_dict_whose_values_are_vectors_or_that_carries_a_batch_key_is_a_batch():
    """A dict whose `values` is a list of vectors or is empty, or that
    carries a key only a batch carries, is a batch."""
    index = VectorDatabase().create("hnsw", dim=2)
    assert index.add({"values": [[0.1, 0.2], [0.3, 0.4]]}).ids == ["vec_1", "vec_2"]
    assert index.add({"values": []}).vector_shape == (0, 2)
    with pytest.raises(ValueError, match="^add received 1 entries under 'ids' and 2 under 'values'"):
        index.add({"values": [0.1, 0.2], "ids": ["a"]})
    assert len(index) == 2


# ------------------------------------------------------------
# A parallel array that is not a list raises under every key
# ------------------------------------------------------------
def test_a_tuple_of_metadata_raises_rather_than_dropping_it():
    """A tuple of metadata mappings raises under either spelling of the key,
    before any record goes in, and a list of the same mappings goes in."""
    index = VectorDatabase().create("hnsw", dim=2)
    for key in ("metadatas", "metadata"):
        with pytest.raises(TypeError) as raised:
            index.add({"ids": ["a", "b"], "vectors": [[0.1, 0.2], [0.3, 0.4]],
                       key: ({"k": 1}, {"k": 2})})
        assert str(raised.value) == (
            f"add expected '{key}' to be a list, got tuple. A batch pairs '{key}' with "
            "'vectors' by position and reads only a list that way, with None for a "
            "record that carries no metadata."
        )
    assert len(index) == 0
    added = index.add({"ids": ["a", "b"], "vectors": [[0.1, 0.2], [0.3, 0.4]],
                       "metadatas": [{"k": 1}, {"k": 2}]})
    assert added.is_success()
    assert [r["metadata"] for r in index.get_records(["a", "b"], return_vector=False)] == [
        {"k": 1}, {"k": 2}]


# ------------------------------------------------------------
# Every record of a batch is parsed on its own
# ------------------------------------------------------------
def test_a_list_batch_parses_each_record_on_its_own():
    """A bad record in a list batch is its own error, named by its id or its
    position, and the records after it are parsed as the records before it."""
    index = VectorDatabase().create("hnsw", dim=4)
    added = index.add({
        "ids": ["a", "bad", "c", "d"],
        "vectors": [[0.1, 0.2, 0.3, 0.4], [0.1], [0.5, 0.6, 0.7, 0.8], [0.9, 0.1, 0.2, 0.3]],
    })
    assert added.ids == ["a", "c", "d"]
    assert (added.total_inserted, added.total_errors) == (3, 1)
    assert added.errors == ["Vector bad: Vector dimension mismatch: expected 4, got 1"]
    assert added.vector_shape == (4, 4)
    assert sorted(record_id for record_id, _ in index.list(10)) == ["a", "c", "d"]

    # A record with no id given is named by its position, and takes no id.
    index = VectorDatabase().create("hnsw", dim=4)
    added = index.add({"vectors": [[0.1, 0.2, 0.3, 0.4], [float("nan"), 0.2, 0.3, 0.4],
                                   [0.5, 0.6, 0.7, 0.8]]})
    assert added.ids == ["vec_1", "vec_2"]
    assert added.errors == ["Vector item_1: Vector contains invalid value at index 0: NaN"]
    assert added.vector_shape == (3, 4)

    # Metadata that does not convert is its record's error and no other's.
    index = VectorDatabase().create("hnsw", dim=2)
    added = index.add({"ids": ["a", "b", "c"], "vectors": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
                       "metadatas": [{"k": 1}, {7: "a key that is not a string"}, {"k": 3}]})
    assert added.ids == ["a", "c"]
    assert len(added.errors) == 1 and added.errors[0].startswith("Vector b: ")


def test_a_numpy_batch_parses_each_record_on_its_own():
    """Metadata that does not convert is its row's error in a NumPy batch,
    and the rows after it go in."""
    index = VectorDatabase().create("hnsw", dim=2)
    added = index.add({"ids": ["a", "b", "c"],
                       "embeddings": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
                                              dtype=np.float32),
                       "metadatas": [{"k": 1}, {7: "a key that is not a string"}, {"k": 3}]})
    assert added.ids == ["a", "c"]
    assert len(added.errors) == 1 and added.errors[0].startswith("Vector b: ")
    assert added.vector_shape == (3, 2)


# ------------------------------------------------------------
# Metadata that does not convert is its record's error in every shape
# ------------------------------------------------------------
def _nested(levels):
    """A mapping nested `levels` deep, past the 128 levels a value may nest
    where `levels` is 128 or more."""
    value = 1
    for _ in range(levels):
        value = {"k": value}
    return value


def key_words(place):
    """The words `errors` names a record with whose metadata holds the key 7
    in the mapping at `place`."""
    return (f"Metadata error: TypeError: the mapping at {place} holds the key 7, of type int, "
            f"and a metadata key is a str, so convert it to one.")


DEPTH_WORDS = ("Metadata error: ValueError: Nested value is deeper than 128 levels, "
               "which is as far as mappings and lists nest.")


@pytest.mark.parametrize("metadata,words", [
    ({7: "a key that is not a string"}, key_words("the entry")),
    ({"outer": {7: "a nested key that is not a string"}}, key_words("key 'outer'")),
    (_nested(200), DEPTH_WORDS),
])
def test_metadata_that_does_not_convert_is_refused_in_every_shape(metadata, words):
    """A record whose metadata does not convert is refused and named in
    `errors` in each of the four shapes, and the records around it go in."""
    vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    metadatas = [{"k": 1}, metadata, {"k": 3}]
    shapes = {
        "single object": {"id": "b", "values": vectors[1], "metadata": metadata},
        "list of records": [{"id": record_id, "values": vector, "metadata": entry}
                            for record_id, vector, entry in zip("abc", vectors, metadatas)],
        "list batch": {"ids": list("abc"), "vectors": vectors, "metadatas": metadatas},
        "array batch": {"ids": list("abc"), "vectors": np.array(vectors, dtype=np.float32),
                        "metadatas": metadatas},
    }
    for shape, data in shapes.items():
        index = VectorDatabase().create("hnsw", dim=2)
        added = index.add(data)
        assert added.errors == [f"Vector b: {words}"], shape
        assert "b" not in index, shape
        assert sorted(record_id for record_id, _ in index.list(10)) == (
            [] if shape == "single object" else ["a", "c"]), shape


def test_a_record_refused_for_its_metadata_takes_no_generated_id():
    """A record given no id is named by its position and leaves the id it
    would have taken to the next record."""
    index = VectorDatabase().create("hnsw", dim=2)
    words = key_words("the entry")
    added = index.add([{"values": [0.1, 0.2], "metadata": {7: "x"}},
                       {"values": [0.3, 0.4], "metadata": {"k": 1}}])
    assert added.errors == [f"Vector item_0: {words}"]
    assert added.ids == ["vec_1"]
    added = index.add({"vectors": [[0.1, 0.2], [0.3, 0.4]], "metadatas": [{7: "x"}, {"k": 1}]})
    assert added.errors == [f"Vector item_0: {words}"]
    assert added.ids == ["vec_2"]
    added = index.add({"vectors": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
                       "metadatas": [{7: "x"}, {"k": 1}]})
    assert added.errors == [f"Vector row_0: {words}"]
    assert added.ids == ["vec_3"]


def _refusing_tokenizer(text):
    raise RuntimeError("the tokenizer refuses " + text)


@pytest.mark.parametrize("sparse,key,bad,words", [
    ({"name": "encoder"}, "sparse", {"dims": [1], "values": "x"},
     "'sparse' values must be a list of numbers"),
    ({"tokenizer": "simple"}, "sparse", {"dims": [1], "values": [1.0]},
     "ValueError: This collection's sparse space takes text alone"),
    ({"name": "encoder"}, "text", "hello",
     "ValueError: This collection's sparse space takes no text"),
    (None, "text", "hello", "ValueError: This collection declares no sparse space"),
    (None, "sparse", {"dims": [1], "values": [1.0]},
     "ValueError: This collection declares no sparse space"),
    ({"name": "counts", "weighting": "bm25"}, "sparse", {"dims": [1], "values": [0.5]},
     "ValueError: Sparse vector value at index 0 is 0.5, and a space weighted by term "
     "frequency takes whole numbers alone"),
    ({"name": "encoder"}, "sparse", {"dims": [2, 1], "values": [1.0, 1.0]},
     "ValueError: Sparse vector dims must be strictly increasing, and the dim at position 1 "
     "is not above the one before it"),
    ({"tokenizer": _refusing_tokenizer}, "text", "hello",
     "RuntimeError: The tokenizer raised RuntimeError: the tokenizer refuses hello"),
], ids=["malformed", "vector-on-a-text-space", "text-on-a-term-id-space",
        "text-with-no-sparse-space", "vector-with-no-sparse-space", "count-not-whole",
        "dims-out-of-order", "tokenizer-raises"])
def test_a_record_refused_for_its_sparse_half_takes_no_generated_id(sparse, key, bad, words):
    """A record given no id and refused for its sparse half before it is
    inserted is named by its position in every shape that carries one, and
    leaves the id it would have taken to the next record, as a record
    refused for its vector or its metadata does."""
    batch_key = "texts" if key == "text" else key
    shapes = {
        "single object": ({"id": None, "values": [0.1, 0.2], key: bad}, "single_object"),
        "list of records": ([{"values": [0.1, 0.2], key: bad}, {"values": [0.3, 0.4]}],
                            "item_0"),
        "list batch": ({"vectors": [[0.1, 0.2], [0.3, 0.4]], batch_key: [bad, None]}, "item_0"),
        "array batch": ({"vectors": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
                         batch_key: [bad, None]}, "row_0"),
    }
    for shape, (data, name) in shapes.items():
        index = VectorDatabase().create("hnsw", dim=2,
                                        **({} if sparse is None else {"sparse": sparse}))
        added = index.add(data)
        assert added.errors == [f"Vector {name}: {words}"], shape
        taken = [] if shape == "single object" else ["vec_1"]
        assert added.ids == taken, shape
        assert index.add({"vectors": [[0.5, 0.6]]}).ids == [f"vec_{len(taken) + 1}"], shape


def test_every_shape_reads_a_metadata_entry_the_same_way():
    """A dict is the record's metadata, a string is kept under `text`, any
    other value under `value`, and `None` is no metadata, in each of the four
    shapes that carry metadata."""
    entries = [{"k": 1}, "plain words", 42, [1, 2], None]
    expected = [{"k": 1}, {"text": "plain words"}, {"value": 42}, {"value": [1, 2]}, {}]
    ids = [f"r{i}" for i in range(len(entries))]
    vectors = [[0.1 * (i + 1), 0.2] for i in range(len(entries))]
    records = [{"id": record_id, "values": vector, "metadata": entry}
               for record_id, vector, entry in zip(ids, vectors, entries)]
    calls = {
        "single object": records,
        "list of records": [records],
        "list batch": [{"ids": ids, "vectors": vectors, "metadatas": entries}],
        "array batch": [{"ids": ids, "vectors": np.array(vectors, dtype=np.float32),
                         "metadatas": entries}],
    }
    for shape, payloads in calls.items():
        index = VectorDatabase().create("hnsw", dim=2)
        for payload in payloads:
            assert index.add(payload).is_success(), shape
        stored = {record["id"]: record["metadata"]
                  for record in index.get_records(ids, return_vector=False)}
        assert stored == dict(zip(ids, expected)), shape


# ------------------------------------------------------------
# A float64 array is read as search reads it
# ------------------------------------------------------------
def test_a_float64_array_is_read_as_its_float32_narrowing():
    """NumPy's default float type, bare and under a batch key, goes in as the
    float32 array it narrows to, as `search` reads it."""
    rows = np.random.default_rng(5).random((3, 4))
    for payload in (rows, {"ids": ["a", "b", "c"], "embeddings": rows},
                    {"ids": ["a", "b", "c"], "vectors": rows}):
        wide = VectorDatabase().create("hnsw", dim=4, space="l2")
        narrow = VectorDatabase().create("hnsw", dim=4, space="l2")
        narrow_payload = (rows.astype(np.float32) if isinstance(payload, np.ndarray)
                          else {**payload, next(k for k in payload if k != "ids"):
                                rows.astype(np.float32)})
        added = wide.add(payload)
        assert added.is_success() and added.vector_shape == (3, 4)
        assert narrow.add(narrow_payload).is_success()
        ids = [record_id for record_id, _ in wide.list(10)]
        assert ids == [record_id for record_id, _ in narrow.list(10)]
        for record_id in ids:
            assert (wide.get_records(record_id)[0]["vector"]
                    == narrow.get_records(record_id)[0]["vector"])


# ------------------------------------------------------------
# vector_shape is the records the input holds
# ------------------------------------------------------------
def test_vector_shape_counts_the_records_the_input_holds():
    index = VectorDatabase().create("hnsw", dim=2)
    assert index.add([]).vector_shape == (0, 2)
    assert index.add({"ids": ["a", "b", "c"],
                      "vectors": [[0.1, 0.2], [0.3], [0.5, 0.6]]}).vector_shape == (3, 2)
    assert index.add([{"id": "d", "values": [0.1, 0.2]},
                      {"id": "e", "values": [0.1]}]).vector_shape == (2, 2)
    assert index.add(np.array([[0.1, 0.2], [np.nan, 0.2]],
                              dtype=np.float32)).vector_shape == (2, 2)


# ------------------------------------------------------------
# A vector past the bound on a vector's norm
# ------------------------------------------------------------
# 2^62 as a float32, the largest norm an index under l2, dot or l1 takes, and
# the next float32 above it.
AT_BOUND = float(np.float32(2.0 ** 62))
PAST_BOUND = float(np.nextafter(np.float32(2.0 ** 62), np.float32(np.inf)))


def past_bound_words(norm):
    """What a refusal says of a norm past the bound after it names the
    vector, with the norm as the engine prints it."""
    return (f"has a Euclidean norm of {repr(float(norm)).replace('e+', 'e')} "
            f"(must be at most 2^62, 4.611686018427388e18, under l2, dot or l1)")


@pytest.mark.parametrize("space", ["l2", "dot", "l1"])
def test_add_refuses_a_vector_past_the_bound_on_its_norm(space):
    """Under l2, dot and l1, add() refuses a record whose Euclidean norm
    passes 2^62 as that record's error, naming its norm and the bound, in
    each input shape, and takes a record at the bound, so no record makes a
    distance overflow. The records around a refused one go in."""
    index = VectorDatabase().create("hnsw", dim=4, space=space, expected_size=20)
    at = [AT_BOUND, 0.0, 0.0, 0.0]
    past = [0.0, -PAST_BOUND, 0.0, 0.0]
    words = past_bound_words(PAST_BOUND)

    result = index.add({"ids": ["a1", "p1"], "embeddings": np.array([at, past], dtype=np.float32)})
    assert (result.total_inserted, result.errors) == (1, [f"Vector p1: {words}"])
    result = index.add(np.array([past, at], dtype=np.float32))
    assert (result.total_inserted, result.errors) == (1, [f"Vector row_0: {words}"])
    result = index.add([{"id": "p2", "values": past}, {"id": "a2", "values": at}])
    assert (result.total_inserted, result.errors) == (1, [f"Vector p2: Vector {words}"])
    result = index.add({"id": "p3", "values": past})
    assert (result.total_inserted, result.errors) == (0, [f"Vector p3: Vector {words}"])
    assert len(index) == 3 and "a1" in index and "a2" in index
    assert not any(name in index for name in ("p1", "p2", "p3"))
    hits = index.search(at, top_k=3)
    assert len(hits) == 3 and all(np.isfinite(hit["score"]) for hit in hits)


@pytest.mark.parametrize("values", [
    [3.0e38, -3.0e38, 3.0e38, -3.0e38],
    [float(np.finfo(np.float32).max), 0.0, 0.0, 0.0],
    [1e-30, -2e-30, 0.0, 1e-30],
])
def test_a_cosine_vector_whose_squares_leave_the_float32_range_is_stored_at_unit_length(values):
    """Under cosine add() takes a vector whose squares overflow or underflow a
    float32 and stores it at unit length in the direction it had."""
    index = VectorDatabase().create("hnsw", dim=4, space="cosine", expected_size=10)
    assert index.add({"id": "big", "values": values}).is_success()
    [stored] = index.get_records("big", return_vector=True)
    vector = np.asarray(stored["vector"], dtype=np.float64)
    assert abs(np.linalg.norm(vector) - 1.0) < 1e-6
    assert (np.sign(vector) == np.sign(np.asarray(values, dtype=np.float64))).all()


# ------------------------------------------------------------
# A two dimensional array is read by rows whatever its layout
# ------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_two_dimensional_array_is_read_by_rows_whatever_its_layout(dtype):
    """add() stores each row of a two dimensional array as NumPy defines it,
    bare and under a batch dict, whether the array is C-ordered,
    Fortran-ordered, strided, in the other byte order or not aligned."""
    rows = (np.arange(12).reshape(3, 4) + 1).astype(dtype)
    for name, array in layouts(rows).items():
        for shape in ("bare", "batch dict"):
            index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10)
            added = (index.add(array) if shape == "bare"
                     else index.add({"ids": ["vec_1", "vec_2", "vec_3"], "embeddings": array}))
            assert added.ids == ["vec_1", "vec_2", "vec_3"], (name, shape, added.errors)
            stored = [index.get_records([i], return_vector=True)[0]["vector"] for i in added.ids]
            assert stored == rows.astype(np.float32).tolist(), (name, shape)


# ------------------------------------------------------------
# A one dimensional array is read by its values whatever its layout
# ------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_one_dimensional_array_is_read_by_its_values_whatever_its_layout(dtype):
    """add() stores a one dimensional array as NumPy defines its values,
    whether it is a column, a reversed view, a stepped view, a copy in the
    other byte order or a copy whose values are not aligned, in every shape
    that takes one vector."""
    values = [1.0, 2.0, 3.0, 4.0]
    for name, array in vector_layouts(np.array(values, dtype=dtype)).items():
        for shape in ("single object", "list of records", "list batch", "bare",
                      "list of vectors"):
            index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10)
            if shape == "single object":
                added = index.add({"id": "x", "values": array})
            elif shape == "list of records":
                added = index.add([{"id": "x", "vector": array}])
            elif shape == "list batch":
                added = index.add({"ids": ["x"], "vectors": [array]})
            elif shape == "bare":
                added = index.add(array)
            else:
                added = index.add([array])
            assert added.is_success(), (name, shape, added.errors)
            [stored] = index.get_records(added.ids, return_vector=True)
            assert stored["vector"] == values, (name, shape)


# ------------------------------------------------------------
# A record whose array holds no real numbers is refused
# ------------------------------------------------------------
def add_in_shape(index, shape, vector, good):
    """Add `vector` in the shape named, as the record of id `x` where the shape
    carries ids, between two records of `good` where the shape holds more than
    one record."""
    if shape == "single object":
        return index.add({"id": "x", "values": vector})
    if shape == "list of records":
        return index.add([{"id": "a", "values": good}, {"id": "x", "vector": vector},
                          {"id": "b", "values": good}])
    if shape == "list batch":
        return index.add({"ids": ["a", "x", "b"], "vectors": [good, vector, good]})
    if shape == "bare":
        return index.add(vector)
    return index.add([good, vector, good])


@pytest.mark.parametrize("dtype", NOT_REAL)
def test_a_record_whose_vector_or_sparse_weights_hold_no_real_numbers_is_refused(dtype):
    """add() names in errors a record whose vector or sparse weights are an
    array of a dtype other than an integer or floating one, in every shape
    that takes one vector, before it reads any of its values, and inserts the
    records around it."""
    good = [0.1, 0.2, 0.3, 0.4]
    vector = not_real(dtype)
    words = (f"TypeError: the vector is an array of dtype {vector.dtype}, and a vector "
             f"holds real numbers, so convert it to an array of an integer or floating dtype.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for shape, label, inserted in (("single object", "Vector x", 0),
                                       ("list of records", "Vector x", 2),
                                       ("list batch", "Vector x", 2),
                                       ("bare", "Single vector error", 0),
                                       ("list of vectors", "Item 1", 2)):
            index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10)
            added = add_in_shape(index, shape, vector, good)
            assert added.errors == [f"{label}: {words}"], shape
            assert added.total_inserted == len(index) == inserted, shape
        index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10,
                                        sparse={"name": "terms"})
        added = index.add([{"id": "a", "values": good, "sparse": {"dims": [1], "values": [1.0]}},
                           {"id": "x", "values": good,
                            "sparse": {"dims": [1, 2, 3, 4], "values": vector}}])
        assert added.errors == [
            f"Vector x: 'sparse' values must be a list of numbers or a one dimensional array "
            f"of an integer or floating dtype, got an array of dtype {vector.dtype}"]
        assert added.ids == ["a"]
    assert caught == []


@pytest.mark.parametrize("dtype", ["int8", "int64", "uint64", "float16"])
def test_a_record_whose_vector_is_an_array_of_any_integer_or_floating_dtype_is_stored(dtype):
    """add() stores a record whose vector is an array of an integer or
    floating dtype of any width as its values, in every shape that takes one
    vector, and takes such an array as sparse weights."""
    values = [1.0, 2.0, 3.0, 4.0]
    for shape in ("single object", "list of records", "list batch", "bare", "list of vectors"):
        index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10)
        added = add_in_shape(index, shape, np.array(values).astype(dtype), values)
        assert added.is_success(), (shape, added.errors)
        for stored in index.get_records(added.ids, return_vector=True):
            assert stored["vector"] == values, shape
    index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10,
                                    sparse={"name": "terms"})
    added = index.add([{"id": "x", "values": values,
                        "sparse": {"dims": [1, 2], "values": np.array([1, 2]).astype(dtype)}}])
    assert added.is_success(), added.errors


# ------------------------------------------------------------
# A NumPy complex value in a record is refused as a Python complex is
# ------------------------------------------------------------
@pytest.mark.parametrize("numpy_complex", NUMPY_COMPLEX)
def test_a_numpy_complex_value_in_a_record_is_refused_as_a_python_complex_is(numpy_complex):
    """add() names in errors a record whose vector or sparse weights hold a
    NumPy complex value as an item of a list or a tuple, in every shape, in
    the words it names a record holding a Python complex in, naming the NumPy
    type, and inserts the records around it."""
    good = [0.1, 0.2, 0.3, 0.4]
    given = getattr(np, numpy_complex)(1.5 + 1j)

    def outcomes(value):
        """What add() gives each shape with `value` as the first item of a
        record's vector, as a list where the shape takes one and as a tuple,
        and as the first item of a record's sparse weights."""
        found = []
        for vector in ([value, 0.2, 0.3, 0.4], (value, 0.2, 0.3, 0.4)):
            for shape in ("single object", "list of records", "list batch", "bare",
                          "list of vectors"):
                if shape == "bare" and isinstance(vector, list):
                    continue
                index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10)
                added = add_in_shape(index, shape, vector, good)
                found.append((shape, added.errors, len(index)))
        index = VectorDatabase().create("hnsw", dim=4, space="l2", expected_size=10,
                                        sparse={"name": "terms"})
        added = index.add([{"id": "a", "values": good, "sparse": {"dims": [1], "values": [1.0]}},
                           {"id": "x", "values": good,
                            "sparse": {"dims": [1, 2], "values": [value, 1.0]}}])
        found.append(("sparse weights", added.errors, len(index)))
        return found

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        python, numpy_given = outcomes(1.5 + 1j), outcomes(given)
    assert numpy_given == [(shape, [as_python_complex_is(error, given) for error in errors], count)
                           for shape, errors, count in python]
    assert caught == []


# ------------------------------------------------------------
# A metadata value comes back as the value it was, or is refused
# ------------------------------------------------------------
METADATA_SHAPES = ("single object", "list of records", "list batch", "array batch")


def add_with_metadata(index, shape, record_id, entry):
    """Add one record of id `record_id` carrying `entry` in the shape named."""
    vector = [0.1, 0.2]
    if shape == "single object":
        return index.add({"id": record_id, "values": vector, "metadata": entry})
    if shape == "list of records":
        return index.add([{"id": record_id, "values": vector, "metadata": entry}])
    if shape == "list batch":
        return index.add({"ids": [record_id], "vectors": [vector], "metadatas": [entry]})
    return index.add({"ids": [record_id], "vectors": np.array([vector], dtype=np.float32),
                      "metadatas": [entry]})


def same(given, back):
    """Whether `back` is `given`, of the same type at every level, a float's
    sign among it."""
    if type(given) is not type(back):
        return False
    if isinstance(given, float):
        return given == back and math.copysign(1, given) == math.copysign(1, back)
    if isinstance(given, dict):
        return given.keys() == back.keys() and all(same(given[k], back[k]) for k in given)
    if isinstance(given, list):
        return len(given) == len(back) and all(same(a, b) for a, b in zip(given, back))
    return given == back


# Each value JSON holds, beside the value it comes back as, which is itself
# but for a NumPy scalar and a str subclass, read by their value.
KEPT = [
    (None, None), (True, True), (False, False), (0, 0), (-(2 ** 63), -(2 ** 63)),
    (2 ** 63 - 1, 2 ** 63 - 1), (0.1, 0.1), (-0.0, -0.0), (1e300, 1e300), ("text", "text"),
    ("", ""), ([1, "a", None, [2.5]], [1, "a", None, [2.5]]),
    ({"nested": {"deep": [True]}}, {"nested": {"deep": [True]}}),
    (np.int64(5), 5), (np.float32(0.5), 0.5), (np.float64(0.25), 0.25), (np.bool_(True), True),
    (type("Sub", (str,), {})("sub"), "sub"),
]


def entry_form(value):
    """The metadata a record whose entry is `value` holds."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {"text" if isinstance(value, str) else "value": value}


@pytest.mark.parametrize("given, back", KEPT, ids=[repr(given)[:30] for given, _ in KEPT])
def test_a_metadata_value_json_holds_comes_back_as_it_was(tmp_path, given, back):
    """A metadata value comes back as the value it was, as the whole entry
    and inside a mapping, in every shape, live, after a replay of the journal
    and after a save and a load."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=50)
    path = tmp_path / "kept.zdb"
    index.journal_to(str(path))
    expected = {}
    for number, shape in enumerate(METADATA_SHAPES):
        for entry, held in ((given, entry_form(back)), ({"v": given}, {"v": back})):
            record_id = f"r{len(expected)}"
            added = add_with_metadata(index, shape, record_id, entry)
            assert added.is_success(), (shape, added.errors)
            expected[record_id] = held

    def holds(target, when):
        records = target.get_records(sorted(expected), return_vector=False)
        for record in records:
            assert same(expected[record["id"]], record["metadata"]), (when, record)

    holds(index, "live")
    del index
    gc.collect()
    replayed = VectorDatabase().load(str(path))
    holds(replayed, "after a replay")
    replayed.checkpoint()
    del replayed
    gc.collect()
    holds(VectorDatabase().load(str(path)), "after a save and a load")


def metadata_refusal(kind, place, shown):
    """The words `errors` names a refused metadata value with, after
    `Metadata error: `."""
    if kind == "type":
        return (f"TypeError: the value at {place} is of type {shown}, and a metadata value is "
                f"None, a bool, an int, a float, a str, a list or a dict, so convert it to one "
                f"of those.")
    if kind == "not finite":
        return (f"ValueError: the value at {place} is {shown}, a float that is not finite, and "
                f"a metadata value is a finite float, so give None or a string in its place.")
    return (f"ValueError: the value at {place} is {shown}, outside the integers from -2^63 to "
            f"2^63 - 1 that a metadata value holds, so give it as a string.")


REFUSED = [
    ((1, "a"), "type", "tuple"), ({3}, "type", "set"), (frozenset({3}), "type", "frozenset"),
    (b"ab", "type", "bytes"), (bytearray(b"ab"), "type", "bytearray"),
    (datetime.date(2026, 11, 21), "type", "date"),
    (datetime.datetime(2026, 11, 21, 10, 30), "type", "datetime"),
    (decimal.Decimal("0.1"), "type", "Decimal"), (fractions.Fraction(1, 3), "type", "Fraction"),
    (complex(1, 2), "type", "complex"), (np.array([1, 2]), "type", "ndarray"),
    (object(), "type", "object"),
    (float("nan"), "not finite", "nan"), (float("inf"), "not finite", "inf"),
    (float("-inf"), "not finite", "-inf"), (np.float32("nan"), "not finite", "nan"),
    (2 ** 63, "range", "9223372036854775808"),
    (-(2 ** 63) - 1, "range", "-9223372036854775809"),
    (2 ** 70, "range", str(2 ** 70)),
    (10 ** 5000, "range", "an integer of 16610 bits"),
    (-(10 ** 6000), "range", "an integer of 19932 bits"),
]


@pytest.mark.parametrize("value, kind, shown", REFUSED,
                         ids=[f"{kind} {shown}"[:30] for _, kind, shown in REFUSED])
def test_a_metadata_value_json_does_not_hold_refuses_its_record(value, kind, shown):
    """A value that would not come back as it was refuses its record, named
    in `errors` after `Metadata error` with the words that say where the
    value sits, in every shape, and the records around it go in."""
    for shape in METADATA_SHAPES:
        for entry, place in ((value, "the entry"), ({"v": value}, "key 'v'"),
                             ({"outer": {"tags": [1, 2, value]}},
                              "key 'outer', key 'tags', item 2")):
            index = VectorDatabase().create("hnsw", dim=2, expected_size=50)
            assert add_with_metadata(index, shape, "a", {"k": 1}).is_success()
            added = add_with_metadata(index, shape, "b", entry)
            assert added.errors == [f"Vector b: Metadata error: "
                                    f"{metadata_refusal(kind, place, shown)}"], (shape, place)
            assert "b" not in index and "a" in index, (shape, place)


# ------------------------------------------------------------
# Metadata as deep as add() takes comes back after a save and a load
# ------------------------------------------------------------
def _lists(levels, innermost=None):
    """`levels` lists, one inside the next, the innermost holding
    `innermost`, or nothing where it is None."""
    value = [] if innermost is None else [innermost]
    for _ in range(levels - 1):
        value = [value]
    return value


def test_metadata_add_takes_comes_back_after_a_save_and_a_load(tmp_path):
    """A field of 126 lists around an int, whose int is at level 128, the
    deepest add() takes, comes back after a save and a load in the array
    batch shape."""
    value = _lists(126, 1)
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added = index.add({"ids": ["k"], "embeddings": np.ones((1, 2), dtype=np.float32),
                       "metadatas": [{"k": value}]})
    assert added.is_success(), added.errors
    index.save(str(tmp_path / "deep.zdb"))
    loaded = VectorDatabase().load(str(tmp_path / "deep.zdb"))
    assert loaded.get_records("k")[0]["metadata"]["k"] == value


@pytest.mark.parametrize("levels, innermost", [(126, 1), (127, None)],
                         ids=["126-around-an-int", "127-empty"])
def test_deep_metadata_comes_back_after_a_save_and_a_load(tmp_path, levels, innermost):
    """A field that reaches level 128, the deepest add() takes, as 126 lists
    around an int or as 127 lists with the innermost empty, comes back after
    a save and a load, and one level more is refused where it is written."""
    value = _lists(levels, innermost)
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added = index.add({"id": "k", "values": [1.0, 0.5], "metadata": {"k": value}})
    assert added.is_success(), added.errors
    deeper = index.add({"id": "d", "values": [1.0, 0.5],
                        "metadata": {"k": _lists(levels + 1, innermost)}})
    assert deeper.errors == [f"Vector d: {DEPTH_WORDS}"], deeper.errors
    index.save(str(tmp_path / "deep.zdb"))
    loaded = VectorDatabase().load(str(tmp_path / "deep.zdb"))
    assert loaded.get_records("k")[0]["metadata"]["k"] == value
    assert len(loaded) == 1


def test_deep_metadata_update_comes_back_after_a_save_and_a_load(tmp_path):
    """A mapping update_metadata() writes whose field reaches level 128 comes
    back after a save and a load."""
    value = _lists(127)
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    assert index.add({"id": "u", "values": [1.0, 0.5], "metadata": {"k": 1}}).is_success()
    assert index.update_metadata("u", {"k": value})
    index.save(str(tmp_path / "updated.zdb"))
    loaded = VectorDatabase().load(str(tmp_path / "updated.zdb"))
    assert loaded.get_records("u")[0]["metadata"]["k"] == value


# ------------------------------------------------------------
# A metadata entry that is not a dict is held to the depth it is kept at
# ------------------------------------------------------------
def _kept_under(entry):
    """The metadata a record whose entry `entry` is not a dict comes back
    with."""
    return {"text": entry} if isinstance(entry, str) else {"value": entry}


@pytest.mark.parametrize("levels, innermost", [(126, 1), (127, None)],
                         ids=["a-scalar-at-level-128", "a-list-at-level-128"])
def test_an_entry_that_is_not_a_dict_is_held_to_the_depth_of_the_value_it_is_kept_as(
        levels, innermost):
    """A metadata entry that is not a dict is kept under `value`, so it is
    held to the depth a field's value is held to. A list entry that reaches
    level 128 there is taken in every shape, and one a level deeper is
    refused where it is written, in the words a field of a dict that deep is
    refused in."""
    for shape in METADATA_SHAPES:
        index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
        field = add_with_metadata(index, shape, "f", {"value": _lists(levels + 1, innermost)})
        assert field.errors == [f"Vector f: {DEPTH_WORDS}"], (shape, field.errors)
        added = add_with_metadata(index, shape, "k", _lists(levels, innermost))
        assert added.is_success(), (shape, added.errors)
        deeper = add_with_metadata(index, shape, "d", _lists(levels + 1, innermost))
        assert deeper.errors == [f"Vector d: {DEPTH_WORDS}"], (shape, deeper.errors)


@pytest.mark.parametrize("levels, innermost", [(126, 1), (127, None)],
                         ids=["a-scalar-at-level-128", "a-list-at-level-128"])
def test_every_entry_add_takes_comes_back_after_a_save_and_a_load(tmp_path, levels, innermost):
    """Every metadata entry add() takes comes back after a save and a load: a
    str, an int, and a list at level 128 and one a level deeper, each where
    add() takes it."""
    entries = {"s": "a str", "i": 7, "at": _lists(levels, innermost),
               "past": _lists(levels + 1, innermost)}
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    taken = {}
    for record_id, entry in entries.items():
        if index.add({"id": record_id, "values": [0.1, 0.2], "metadata": entry}).is_success():
            taken[record_id] = entry
    assert {"s", "i", "at"} <= set(taken), sorted(taken)
    index.save(str(tmp_path / "entries.zdb"))
    loaded = VectorDatabase().load(str(tmp_path / "entries.zdb"))
    assert len(loaded) == len(taken)
    for record_id, entry in taken.items():
        assert loaded.get_records(record_id)[0]["metadata"] == _kept_under(entry), record_id


# ------------------------------------------------------------
# A metadata key that is not a str is refused with its place
# ------------------------------------------------------------
@pytest.mark.parametrize("metadata, words", [
    ({1: "x"}, "the mapping at the entry holds the key 1, of type int"),
    ({"outer": [{"inner": {(1, 2): "x"}}]},
     "the mapping at key 'outer', item 0, key 'inner' holds the key (1, 2), of type tuple"),
    ({10 ** 5000: "x"}, "the mapping at the entry holds a key of type int"),
    ({"outer": {(10 ** 5000,): "x"}}, "the mapping at key 'outer' holds a key of type tuple"),
], ids=["entry", "nested", "integer past the limit", "tuple past the limit"])
def test_a_metadata_key_that_is_not_a_str_is_refused_with_its_place(metadata, words):
    """A key that is not a str refuses its record with TypeError, in words
    that name the mapping holding it, the key as Python writes it where
    Python's limit on the digits of an integer string lets it, and its
    type, and the records around it go in."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added = index.add({"ids": ["a", "b"], "embeddings": np.ones((2, 2), dtype=np.float32),
                       "metadatas": [metadata, {"k": 1}]})
    assert added.errors == [f"Vector a: Metadata error: TypeError: {words}, and a metadata "
                            f"key is a str, so convert it to one."], added.errors
    assert added.ids == ["b"]


# ------------------------------------------------------------
# A str holding a lone surrogate is refused in words that say so
# ------------------------------------------------------------
SURROGATE = "a" + chr(0xD800) + "b"


@pytest.mark.parametrize("entry, place", [
    (SURROGATE, "the entry"), ({"k": SURROGATE}, "key 'k'"),
    ({"k": [1, {"j": SURROGATE}]}, "key 'k', item 1, key 'j'"),
], ids=["entry", "value", "nested"])
def test_a_metadata_str_holding_a_lone_surrogate_is_refused_in_true_words(entry, place):
    """A str holding a lone surrogate, which UTF-8 does not encode, refuses
    its record with ValueError in words that say so, in every shape, and the
    records around it go in."""
    for shape in METADATA_SHAPES:
        index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
        assert add_with_metadata(index, shape, "a", {"k": 1}).is_success()
        added = add_with_metadata(index, shape, "b", entry)
        assert added.errors == [
            f"Vector b: Metadata error: ValueError: the value at {place} is a str holding a "
            f"lone surrogate, which a metadata value cannot hold, so remove it."
        ], (shape, added.errors)
        assert "b" not in index and "a" in index, shape


@pytest.mark.parametrize("entry, place", [
    ({SURROGATE: 1}, "the entry"), ({"k": [{SURROGATE: 1}]}, "key 'k', item 0"),
], ids=["entry", "nested"])
def test_a_metadata_key_holding_a_lone_surrogate_is_refused_in_true_words(entry, place):
    """A key that is a str holding a lone surrogate refuses its record with
    ValueError in words naming the mapping holding it and the key as Python
    writes it, in every shape, and the records around it go in."""
    for shape in METADATA_SHAPES:
        index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
        assert add_with_metadata(index, shape, "a", {"k": 1}).is_success()
        added = add_with_metadata(index, shape, "b", entry)
        assert added.errors == [
            f"Vector b: Metadata error: ValueError: the mapping at {place} holds the key "
            f"{SURROGATE!r}, a str holding a lone surrogate, which a metadata key cannot "
            f"hold, so remove it."
        ], (shape, added.errors)
        assert "b" not in index and "a" in index, shape


# ------------------------------------------------------------
# An id that is not a str refuses its record
# ------------------------------------------------------------
@pytest.mark.parametrize("bad, words", [
    (5, "TypeError: the id is of type int, and an id is a str, so convert it to one."),
    (2.5, "TypeError: the id is of type float, and an id is a str, so convert it to one."),
    (b"a", "TypeError: the id is of type bytes, and an id is a str, so convert it to one."),
    (SURROGATE, "ValueError: the id is a str holding a lone surrogate, which an id cannot "
                "hold, so remove it."),
], ids=["int", "float", "bytes", "surrogate"])
def test_an_id_that_is_not_a_str_refuses_its_record(bad, words):
    """A record whose id is not a str, or is a str holding a lone surrogate,
    is refused in `errors`, named by its position, rather than taking a
    generated id, in every shape, and the records around it go in under
    their own ids. An id of None is an id left out, so its record takes a
    generated id."""
    vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    shapes = {
        "single object": ({"id": bad, "values": vectors[1]}, "single_object", []),
        "list of records": ([{"id": record_id, "values": vector}
                             for record_id, vector in zip(["a", bad, "c"], vectors)],
                            "item_1", ["a", "c"]),
        "list batch": ({"ids": ["a", bad, "c"], "vectors": vectors}, "item_1", ["a", "c"]),
        "array batch": ({"ids": ["a", bad, "c"], "vectors": np.array(vectors, dtype=np.float32)},
                        "row_1", ["a", "c"]),
    }
    for shape, (data, position, kept) in shapes.items():
        index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
        added = index.add(data)
        assert added.errors == [f"Vector {position}: {words}"], (shape, added.errors)
        assert added.ids == kept, shape
        assert len(index) == len(kept), shape
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added = index.add([{"id": None, "values": [0.1, 0.2]}, {"id": "a", "values": [0.3, 0.4]}])
    assert added.errors == []
    assert added.ids == ["vec_1", "a"]


# ------------------------------------------------------------
# A float that a float64 holds only rounded
# ------------------------------------------------------------
class Rounded:
    """A real number held exactly, which a float64 may hold only rounded. It
    registers as numbers.Real, as numpy's float types do."""

    def __init__(self, numerator, denominator):
        self.fraction = fractions.Fraction(numerator, denominator)

    def __float__(self):
        return float(self.fraction)

    def __eq__(self, other):
        try:
            return fractions.Fraction(other) == self.fraction
        except (TypeError, ValueError):
            return NotImplemented

    def __hash__(self):
        return hash(self.fraction)

    def __repr__(self):
        return f"Rounded({self.fraction})"


numbers.Real.register(Rounded)


def test_a_float_a_float64_holds_only_rounded_is_refused():
    """A metadata value comes back as the value it was. A float of another
    type that a float64 holds only rounded cannot, so add() refuses its
    record with ValueError, naming its place, its value and its type, and one
    a float64 holds exactly is read by its value and comes back equal to it."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    rounded = index.add({"id": "third", "values": [0.1, 0.2], "metadata": {"x": Rounded(1, 3)}})
    assert rounded.errors == [
        "Vector third: Metadata error: ValueError: the value at key 'x' is Rounded(1/3), of type "
        "Rounded, which a float64 holds only rounded, so give it as a float or a string."
    ], rounded.errors
    exact = index.add({"id": "half", "values": [0.1, 0.2],
                       "metadata": {"x": Rounded(1, 2), "y": np.float32(0.1)}})
    assert exact.is_success(), exact.errors
    [record] = index.get_records("half")
    assert record["metadata"] == {"x": 0.5, "y": float(np.float32(0.1))}


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
                    reason="numpy.longdouble is no wider than float64 here")
def test_a_longdouble_a_float64_holds_only_rounded_is_refused():
    """Where numpy.longdouble is wider than float64, a value of it that a
    float64 holds only rounded is refused, naming its place, and one a
    float64 holds exactly comes back equal to it."""
    third = np.longdouble(1) / np.longdouble(3)
    assert np.longdouble(float(third)) != third
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    rounded = index.add({"id": "third", "values": [0.1, 0.2], "metadata": {"x": third}})
    assert rounded.total_errors == 1, rounded.errors
    assert "the value at key 'x'" in rounded.errors[0], rounded.errors
    assert "which a float64 holds only rounded" in rounded.errors[0], rounded.errors
    exact = index.add({"id": "half", "values": [0.1, 0.2], "metadata": {"x": np.longdouble(0.5)}})
    assert exact.is_success(), exact.errors
    assert index.get_records("half")[0]["metadata"] == {"x": 0.5}


# ------------------------------------------------------------
# A finite value past what a float32 holds
# ------------------------------------------------------------
def test_add_names_a_value_past_the_float32_range_as_given():
    """A finite value past what a float32 holds is refused, and add() names
    it as the caller gave it, in every shape that reads a list or a float64
    array. A NaN or an infinity given is named as it was."""
    given = "contains invalid value at index 0: 1e39, which a float32 holds as inf"
    shapes = {
        "single object": ({"id": "a", "values": [1e39, 0.0]}, f"Vector a: Vector {given}"),
        "list of records": ([{"id": "a", "values": [1e39, 0.0]}], f"Vector a: Vector {given}"),
        "list batch": ({"ids": ["a"], "vectors": [[1e39, 0.0]]}, f"Vector a: Vector {given}"),
        "float64 array batch": ({"ids": ["a"], "vectors": np.array([[1e39, 0.0]])},
                                f"Vector a: {given} (must be finite)"),
        "bare float64 array": (np.array([[1e39, 0.0]]), f"Vector row_0: {given} (must be finite)"),
        "an infinity given": ({"id": "a", "values": [math.inf, 0.0]},
                              "Vector a: Vector contains invalid value at index 0: inf"),
    }
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    for shape, (data, error) in shapes.items():
        added = index.add(data)
        assert added.errors == [error], (shape, added.errors)
    assert len(index) == 0


def test_add_names_a_value_past_the_float32_range_as_given_in_an_array_that_is_not_aligned():
    """A float64 batch that is neither C-ordered nor aligned, such as a field
    of a packed structured array, is read through NumPy's C-ordered and
    aligned copy of it, so a refusal of a value past what a float32 holds
    names the value given in every row."""
    packed = np.zeros(2, dtype=[("pad", "u1"), ("v", "<f8", (2,))])
    packed["v"] = [[1e39, 0.0], [0.0, 1e39]]
    rows = packed["v"]
    assert not rows.flags["C_CONTIGUOUS"] and not rows.flags["ALIGNED"]
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added = index.add({"ids": ["a", "b"], "vectors": rows})
    assert added.errors == [
        "Vector a: contains invalid value at index 0: 1e39, which a float32 holds as inf "
        "(must be finite)",
        "Vector b: contains invalid value at index 1: 1e39, which a float32 holds as inf "
        "(must be finite)",
    ], added.errors
    assert len(index) == 0


# ------------------------------------------------------------
# A key that add() does not read
# ------------------------------------------------------------
KEY_VECTOR = [0.1, 0.2]
OTHER_VECTOR = [0.5, 0.25]


def unread(keys, of, under="it"):
    """The warning add() gives where the dicts of a call hold `keys`, written
    as the warning lists them, that it does not read."""
    fields, metadata = {
        "record": ("'id', one of 'vector' and 'values', 'metadata', 'sparse' and 'text'",
                   "metadata"),
        "batch": ("'ids', one of 'vectors', 'embeddings' and 'values', one of 'metadatas' and "
                  "'metadata', 'sparse' and 'texts'", "metadatas"),
    }[of]
    return (f"add() does not read the {keys} of a {of}, so nothing under {under} is stored. The "
            f"keys of a {of} are {fields}. Use one of these names, or put the data in "
            f"'{metadata}'.")


def add_and_catch(index, data):
    """What add() returns for `data`, and the words of each warning it gives,
    each a UserWarning at the line of the call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        added = index.add(data)
    assert {(w.category, w.filename, w.lineno) for w in caught} <= {(UserWarning, __file__, line)}
    return added, [str(w.message) for w in caught]


@pytest.mark.parametrize("data, words, stored", [
    ({"id": "a", "vector": KEY_VECTOR, "metadata": {"k": 1}, "title": "x"},
     unread("key 'title'", "record"), [("a", KEY_VECTOR, {"k": 1})]),
    ({"id": "a", "values": KEY_VECTOR, "metadatas": {"k": 1}},
     unread("key 'metadatas'", "record"), [("a", KEY_VECTOR, {})]),
    ({"vector": KEY_VECTOR, "title": None},
     unread("key 'title'", "record"), [("vec_1", KEY_VECTOR, {})]),
    ([{"id": "a", "vector": KEY_VECTOR, "title": "x"},
      {"id": "b", "vector": OTHER_VECTOR, "metadata": {"k": 1}},
      [0.3, 0.4],
      {"id": "c", "vector": OTHER_VECTOR, "author": "y", "title": "z"}],
     unread("keys 'author' and 'title'", "record", "them"),
     [("a", KEY_VECTOR, {}), ("b", OTHER_VECTOR, {"k": 1}), ("vec_1", [0.3, 0.4], {}),
      ("c", OTHER_VECTOR, {})]),
    ({"ids": ["a", "b"], "vectors": [KEY_VECTOR, OTHER_VECTOR], "documents": ["x", "y"]},
     unread("key 'documents'", "batch"), [("a", KEY_VECTOR, {}), ("b", OTHER_VECTOR, {})]),
    ({"ids": ["a"], "embeddings": np.array([KEY_VECTOR], dtype=np.float32), "documents": ["x"]},
     unread("key 'documents'", "batch"), [("a", KEY_VECTOR, {})]),
    ({"id": ["a"], "vectors": [KEY_VECTOR], "text": ["x"]},
     unread("keys 'id' and 'text'", "batch", "them"), [("vec_1", KEY_VECTOR, {})]),
], ids=["a-record", "the-spelling-of-a-batch", "a-record-with-no-id", "a-list", "a-batch-of-lists",
        "a-batch-with-an-array", "the-spelling-of-a-record"])
def test_add_warns_once_of_the_keys_it_does_not_read_and_stores_the_records(data, words, stored):
    """A call whose dicts hold keys that add() does not read gives one
    UserWarning, at the line of the call, that names each of them once, in
    order, and stores the records as it does without them."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    added, warned = add_and_catch(index, data)
    assert warned == [words]
    assert (added.ids, added.errors) == ([record_id for record_id, _, _ in stored], [])
    records = {record["id"]: record for record in index.get_records(added.ids)}
    for record_id, vector, metadata in stored:
        assert records[record_id]["vector"] == [np.float32(value) for value in vector]
        assert records[record_id]["metadata"] == metadata


@pytest.mark.parametrize("data, words, vector, metadata", [
    ({"id": "a", "values": KEY_VECTOR, "vector": OTHER_VECTOR},
     unread("key 'vector'", "record"), KEY_VECTOR, {}),
    ([{"id": "a", "values": OTHER_VECTOR, "vector": KEY_VECTOR}],
     unread("key 'values'", "record"), KEY_VECTOR, {}),
    ({"ids": ["a"], "values": [OTHER_VECTOR], "embeddings": [OTHER_VECTOR],
      "vectors": [KEY_VECTOR]},
     unread("keys 'embeddings' and 'values'", "batch", "them"), KEY_VECTOR, {}),
    ({"ids": ["a"], "vectors": [KEY_VECTOR], "metadata": [{"k": 1}], "metadatas": [{"k": 2}]},
     unread("key 'metadata'", "batch"), KEY_VECTOR, {"k": 2}),
], ids=["a-record", "a-list", "the-vectors-of-a-batch", "the-metadata-of-a-batch"])
def test_a_second_spelling_beside_the_one_add_reads_is_a_key_it_does_not_read(data, words, vector,
                                                                             metadata):
    """Where a dict holds two spellings of one field, add() reads one of them
    and names the other in its warning."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    added, warned = add_and_catch(index, data)
    assert warned == [words]
    assert added.ids == ["a"]
    [record] = index.get_records(["a"])
    assert record["vector"] == [np.float32(value) for value in vector]
    assert record["metadata"] == metadata


def test_the_warning_of_unread_keys_names_five_and_counts_the_others():
    """The warning lists the first five keys in order whatever the order the
    dicts hold them in, and says how many more there are."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    records = [{"id": str(i), "vector": KEY_VECTOR, f"key_{9 - i}": i, "key_1": 0}
               for i in range(9)]
    added, warned = add_and_catch(index, records)
    assert added.total_inserted == 9
    assert warned == [unread("keys 'key_1', 'key_2', 'key_3', 'key_4', 'key_5' and 4 more",
                             "record", "them")]


def test_the_warning_of_unread_keys_writes_a_key_as_python_does():
    """A key that is not a str is one that add() does not read, and a key of
    any kind is written as repr() writes it, or by its type where repr()
    raises."""
    class Silent:
        def __repr__(self):
            raise RuntimeError("no words")

    index = VectorDatabase().create("hnsw", dim=2, expected_size=20)
    for key, written in ((5, "5"), (None, "None"), (b"id", "b'id'"), (("a", 1), "('a', 1)"),
                         ("", "''"), ("it's", '"it\'s"'), ("a\0b", "'a\\x00b'"),
                         ("\ud800", "'\\ud800'"), ("ID", "'ID'"), (Silent(), "of type Silent")):
        added, warned = add_and_catch(index, {"id": "a", "vector": KEY_VECTOR, key: 1})
        assert added.is_success(), written
        assert warned == [unread(f"key {written}", "record")]


def test_a_dict_of_another_class_is_read_by_the_keys_it_stores():
    """A subclass of dict is read as a dict is, so its unread keys are named,
    and no key that it does not store is."""
    class Missing(dict):
        def __missing__(self, key):
            return 1

        def keys(self):
            return ["title"]

    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    for kind in (Missing, collections.OrderedDict,
                 lambda items: collections.defaultdict(list, items)):
        held = kind({"id": "a", "vector": KEY_VECTOR})
        assert add_and_catch(index, held)[1] == []
        held["note"] = "x"
        for data in (held, [held]):
            added, warned = add_and_catch(index, data)
            assert added.ids == ["a"]
            assert warned == [unread("key 'note'", "record")]


def test_a_warning_of_unread_keys_turned_into_an_error_leaves_nothing_stored():
    """Where warnings are errors, add() raises the warning before it reads a
    text, takes a generated id or stores a record, so nothing of the call is
    left half done."""
    texts = []

    def tokenizer(text):
        texts.append(text)
        return text.split()

    index = VectorDatabase().create("hnsw", dim=2, expected_size=10,
                                    sparse={"tokenizer": tokenizer})
    data = {"vectors": [KEY_VECTOR, OTHER_VECTOR], "texts": ["one", "two"], "documents": [1, 2]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning) as raised:
            index.add(data)
    assert str(raised.value) == unread("key 'documents'", "batch")
    assert (len(index), texts) == (0, [])
    del data["documents"]
    assert index.add(data).ids == ["vec_1", "vec_2"]
    assert texts == ["one", "two"]


def test_unread_keys_are_named_beside_the_errors_of_the_records():
    """A record that add() refuses is counted as it is without the key, and
    the warning names the key of a refused record too."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10)
    added, warned = add_and_catch(index, [{"id": "a", "vector": [0.1], "title": 1},
                                          {"id": "b", "vectors": [KEY_VECTOR]},
                                          {"id": "c", "vector": KEY_VECTOR}])
    assert added.ids == ["c"]
    assert added.errors == ["Vector a: Vector dimension mismatch: expected 2, got 1",
                            "Vector b: Missing 'vector' or 'values' key in item"]
    assert warned == [unread("keys 'title' and 'vectors'", "record", "them")]


def test_a_call_that_raises_or_reads_every_key_gives_no_warning():
    """add() names unread keys only where the call returns, and gives no
    warning where it reads every key."""
    index = VectorDatabase().create("hnsw", dim=2, expected_size=10, sparse={"tokenizer": "simple"})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for data, refused in (
            ({"ids": ["a"], "title": 1}, ValueError),
            ({"ids": ["a", "b"], "vectors": [KEY_VECTOR], "title": 1}, ValueError),
            ({"ids": ("a",), "vectors": [KEY_VECTOR], "title": 1}, TypeError),
            ([{"id": "a", "vector": KEY_VECTOR, "title": 1}, 5], TypeError),
        ):
            with pytest.raises(refused):
                index.add(data)
        assert len(index) == 0
        for data in (
            {"id": "a", "vector": KEY_VECTOR, "metadata": {"k": 1}, "sparse": None, "text": "x"},
            {"id": "b", "values": KEY_VECTOR},
            [{"id": "c", "values": KEY_VECTOR, "text": "x"}, {"vector": KEY_VECTOR}, KEY_VECTOR],
            {"ids": ["d"], "vectors": [KEY_VECTOR], "metadatas": [{"k": 1}], "sparse": [None],
             "texts": ["x"]},
            {"embeddings": np.array([KEY_VECTOR]), "metadata": [{"k": 1}]},
            {"values": [KEY_VECTOR]},
            np.array([KEY_VECTOR]),
        ):
            assert index.add(data).is_success(), data
    assert [str(w.message) for w in caught] == []
    assert add_and_catch(index, {"id": "a", "vector": KEY_VECTOR, "title": 1})[1] == [
        unread("key 'title'", "record")]


# ------------------------------------------------------------
# An array of rows that add() does not read
# ------------------------------------------------------------
def rows_refused(array):
    """The error add() leaves for `array`, given by itself, where it does not
    read it."""
    return (f"Single vector error: TypeError: the array has {array.ndim} dimensions and dtype "
            f"{array.dtype}, and add() reads a two dimensional array of float32 or float64, so "
            f"convert it to one.")


@pytest.mark.parametrize("array", [
    np.ones((3, 2), dtype=np.int64), np.ones((3, 2), dtype=np.uint8),
    np.ones((3, 2), dtype=np.float16), np.ones((1, 2), dtype=np.int32),
    np.ones((3, 2), dtype=bool), np.ones((3, 2), dtype=np.complex64),
    np.ones((3, 2), dtype=object), np.ones((3, 2), dtype=">i4"),
    np.ones((2, 3, 2), dtype=np.float32), np.ones((2, 3, 2), dtype=np.int64),
], ids=lambda array: f"{array.dtype}-{array.ndim}d")
def test_an_array_of_rows_that_add_does_not_read_names_its_dtype_and_the_one_to_pass(array):
    """An array of two or more dimensions given by itself, other than a two
    dimensional one of float32 or float64, leaves one error that names its
    dimensions, its dtype and what to pass, and the array converted as the
    error says goes in."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    added = index.add(array)
    assert added.errors == [rows_refused(array)]
    assert (added.total_inserted, added.total_errors, len(index)) == (0, 1, 0)
    converted = index.add(np.ones(array.shape, dtype=np.float32).reshape(-1, 2))
    assert converted.is_success()
    assert converted.total_inserted == array.size // 2


@pytest.mark.parametrize("array", [
    np.ones((1, 2), dtype=np.float32), np.ones((3, 2), dtype=np.int64),
    np.ones((1, 1, 2), dtype=np.float64), np.array(1.0, dtype=np.float32),
], ids=["one-row", "rows", "three-dimensions", "no-dimension"])
def test_a_vector_that_is_an_array_of_other_than_one_dimension_is_refused_by_its_dimensions(array):
    """A record's vector, an item of a list and an item of a batch is one
    vector, so an array of another number of dimensions there is that
    record's error, naming its dimensions and what to pass."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    words = (f"TypeError: the vector is an array of {array.ndim} dimensions, and a vector has "
             f"one, so pass an array of one dimension.")
    forms = [
        ({"id": "a", "vector": array}, "Vector a"),
        ([{"id": "a", "values": array}], "Vector a"),
        ([array], "Item 0"),
        ({"ids": ["a"], "vectors": [array]}, "Vector a"),
    ]
    if array.ndim == 0:
        forms.append((array, "Single vector error"))
    for data, name in forms:
        added = index.add(data)
        assert added.errors == [f"{name}: {words}"]
        assert (added.total_inserted, len(index)) == (0, 0)


@pytest.mark.parametrize("value, type_name", [
    ("ab", "str"), (5, "int"), (None, "NoneType"), ({"x": 1.0}, "dict"), ({1.0, 2.0}, "set"),
    (iter([1.0, 2.0]), "list_iterator"),
], ids=["str", "int", "none", "dict", "set", "iterator"])
def test_a_vector_that_is_no_sequence_is_refused_by_its_type(value, type_name):
    """A record's vector that is neither an array nor a sequence of values is
    that record's error, naming its type and what a vector is."""
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    words = (f"Vector a: TypeError: the vector is of type {type_name}, and a vector is a list of "
             f"numbers or an array of one dimension.")
    for data in ({"id": "a", "vector": value}, [{"id": "a", "values": value}],
                 {"ids": ["a"], "vectors": [value]}):
        added = index.add(data)
        assert (added.errors, added.total_inserted, len(index)) == ([words], 0, 0)


def test_what_the_values_of_a_vector_raise_is_told_in_the_record_error():
    """A value that is no number, and an exception a sequence raises while it
    is read, keep their own words in the record's error."""
    class Refuses:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            raise RuntimeError("no value yet")

    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    for value, words in (((1.0, "b"), "TypeError: must be real number, not str"),
                         (Refuses(), "RuntimeError: no value yet")):
        added = index.add({"id": "a", "vector": value})
        assert added.errors == [f"Vector a: Vector extraction error: {words}"]


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "float16"])
@pytest.mark.parametrize("kind", [np.asarray, np.asmatrix], ids=["array", "matrix"])
def test_an_array_of_one_column_is_one_vector_where_numpy_reads_its_rows_as_numbers(kind, dtype):
    """Under a NumPy that converts an array of one value to a number, an array
    of one column given by itself is one vector. Under any other it is an
    array of rows that add() does not read."""
    column = kind(np.array([[1], [2]], dtype=dtype))
    index = VectorDatabase().create("hnsw", dim=2, space="l2", expected_size=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            float(column[0])
        except TypeError:
            errors, vectors = [rows_refused(column)], []
        else:
            errors, vectors = [], [[1.0, 2.0]]
        added = index.add(column)
    assert added.errors == errors
    assert [record["vector"] for record in index.get_records(added.ids)] == vectors
