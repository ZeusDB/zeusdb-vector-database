"""Index construction, parameter validation and index type discovery."""

import contextlib
import copy
import functools
import inspect
import json
import pickle
import re
import sys
import warnings
from collections import UserString
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import version

import numpy as np
import pytest

import zeusdb_vector_database
from zeusdb_vector_database import HNSWIndex, VectorDatabase
from zeusdb_vector_database._engine import _create_hnsw_index


def _build_rust(dim=16, space="cosine", m=16, ef_construction=200,
                expected_size=1000, quantization_config=None):
    """Call the extension factory directly, bypassing the Python factory.

    The extension's constructor is reachable without VectorDatabase.create, so
    a rule enforced only there is not a rule. This is the path those rules
    have to hold on.
    """
    return _create_hnsw_index(
        dim=dim,
        space=space,
        m=m,
        ef_construction=ef_construction,
        expected_size=expected_size,
        quantization_config=quantization_config,
    )

# ------------------------------------------------------------
# Test 1: Test the creation of an HNSW index with default parameters
# ------------------------------------------------------------
def test_create_index_hnsw_default():
    vdb = VectorDatabase()
    # index_type defaults to hnsw. dim does not default, so it is given.
    index = vdb.create(dim=1536)
    assert index is not None
    assert index.info() is not None
    assert index.dim == 1536

# ------------------------------------------------------------
# Test 2: Test the creation of an HNSW index with custom parameters
# ------------------------------------------------------------
def test_create_index_hnsw_custom():
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4, expected_size=10)
    assert index is not None
    stats = index.get_stats()
    assert stats["dimension"] == "4"
    assert stats["expected_size"] == "10"

# ------------------------------------------------------------
# Test 18: Test parameter validation during index creation
# ------------------------------------------------------------
def test_index_creation_validation():
    vdb = VectorDatabase()
    
    # Test invalid dimension
    with pytest.raises(ValueError):
        vdb.create("hnsw", dim=0)
    
    # Test invalid ef_construction
    with pytest.raises(ValueError):
        vdb.create("hnsw", dim=4, ef_construction=0)
    
    # Test invalid expected_size
    with pytest.raises(ValueError):
        vdb.create("hnsw", dim=4, expected_size=0)
    
    # Test invalid m
    with pytest.raises(ValueError):
        vdb.create("hnsw", dim=4, m=300)  # > 256
    
    # Test invalid space
    with pytest.raises(ValueError):
        vdb.create("hnsw", dim=4, space="invalid")

# ------------------------------------------------------------
# Test 20: Test case insensitive distance metrics
# ------------------------------------------------------------
def test_case_insensitive_metrics():
    vdb = VectorDatabase()
    
    # Test lowercase
    index1 = vdb.create("hnsw", dim=4, space="cosine")
    assert index1 is not None
    
    # Test uppercase
    index2 = vdb.create("hnsw", dim=4, space="COSINE")
    assert index2 is not None
    
    # Test mixed case
    index3 = vdb.create("hnsw", dim=4, space="Cosine")
    assert index3 is not None

# ------------------------------------------------------------
# Test 25: Test new create() method with various index types
# ------------------------------------------------------------
def test_new_create_method():
    vdb = VectorDatabase()
    
    # Test default (should create HNSW)
    index1 = vdb.create(dim=1536)
    assert index1 is not None
    assert "hnsw" in index1.info().lower()
    
    # Test explicit HNSW
    index2 = vdb.create("hnsw", dim=128)
    assert index2 is not None
    stats = index2.get_stats()
    assert stats["dimension"] == "128"
    assert stats["index_type"] == "HNSW"
    
    # Test case insensitive index type
    index3 = vdb.create("HNSW", dim=64)
    assert index3 is not None
    
    # Test invalid index type
    with pytest.raises(ValueError, match="Unknown index type"):
        vdb.create("invalid_type")

# ------------------------------------------------------------
# Test 26: Test available_index_types method
# ------------------------------------------------------------
def test_available_index_types():
    vdb = VectorDatabase()
    
    # Test class method
    available = VectorDatabase.available_index_types()
    assert isinstance(available, list)
    assert "hnsw" in available
    assert len(available) >= 1
    
    # Test instance method
    available_instance = vdb.available_index_types()
    assert available_instance == available

# ------------------------------------------------------------
# Test 87: get_space returns the configured distance metric
# ------------------------------------------------------------
@pytest.mark.parametrize("requested,expected", [
    ("cosine", "cosine"),
    ("l2", "l2"),
    ("l1", "l1"),
    ("COSINE", "cosine"),
    ("L2", "l2"),
    ("Cosine", "cosine"),
])
def test_get_space(requested, expected):
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4, space=requested)

    # The space is normalized to lower case at construction, so get_space
    # reports the canonical form rather than the spelling that was passed.
    assert index.get_space() == expected
    assert index.get_stats()["space"] == expected
    assert f"space={expected}" in index.info()

# ------------------------------------------------------------
# Test 88: the dim getter property
# ------------------------------------------------------------
def test_dim_property():
    vdb = VectorDatabase()

    index = vdb.create("hnsw", dim=384)
    assert index.dim == 384
    assert isinstance(index.dim, int)

    # It is a read only getter, not a settable attribute.
    with pytest.raises(AttributeError):
        index.dim = 128

    # It agrees with the string form get_stats reports and does not move when
    # vectors are added.
    assert index.get_stats()["dimension"] == "384"
    index.add({"id": "a", "values": [0.1] * 384, "metadata": {}})
    assert index.dim == 384

    # dim has no default, since an index built at a width the caller did not
    # choose rejects every vector of any other width.
    with pytest.raises(TypeError, match="requires 'dim'"):
        vdb.create()
    with pytest.raises(TypeError, match="requires 'dim'"):
        vdb.create("hnsw")
    with pytest.raises(TypeError, match="requires 'dim'"):
        vdb.create("hnsw", space="l2", m=16, expected_size=100)

    # The message names the parameter and says why there is no default.
    with pytest.raises(TypeError, match="no default because dim has to equal"):
        vdb.create("hnsw")

    # An unknown index type is still reported before dim is looked at, so the
    # two mistakes do not mask each other.
    with pytest.raises(ValueError, match="Unknown index type"):
        vdb.create("ivf")

    # Given, it is what the index reports.
    assert vdb.create("hnsw", dim=1536).dim == 1536
    assert vdb.create(dim=384).dim == 384

# ------------------------------------------------------------
# Test 89: version reporting
# ------------------------------------------------------------
def test_version_reporting():
    """The package version is the only version.

    The index carries no get_version_number and no get_code_version. There is
    one version identifier and it does not vary between indexes, which the
    package version satisfies.
    """
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4)

    assert not hasattr(index, "get_version_number")
    assert not hasattr(index, "get_code_version")

    assert isinstance(zeusdb_vector_database.__version__, str)
    assert zeusdb_vector_database.__version__
    assert (
        version("zeusdb-vector-database") == zeusdb_vector_database.__version__
    )

# ------------------------------------------------------------
# Test 90: get_performance_info reports only what the code does
# ------------------------------------------------------------
def test_get_performance_info_reports_only_real_behaviour():
    """An adapter calls this method, so it stays and its fields are fixed.

    add() inserts one record at a time on every index, so the info reports a
    sequential insertion path and carries no field describing a parallel
    insert. The fields on concurrent and batched search are kept.
    """
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4)

    info = index.get_performance_info()
    assert isinstance(info, dict)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in info.items())

    assert set(info) == {
        "search_speedup_expected",
        "search_bottleneck",
        "benefits",
        "insertion_path",
    }
    assert info["insertion_path"] == "sequential"
    assert "parallel_insert" not in info["benefits"]

    for gone in ("insertion_speedup_expected", "insertion_bottleneck", "limitation"):
        assert gone not in info

    # A quantized index adds the two quantization keys and nothing else.
    #
    # No key reports memory saved. 1 - 1/compression_ratio is the share of a
    # vector a code replaces rather than the memory the index saves, and under
    # quantized_with_raw the index keeps every raw vector, so the ratio is
    # reported as quantization_compression alone.
    quantized = vdb.create(
        "hnsw",
        dim=16,
        quantization_config={"type": "pq", "subvectors": 4, "bits": 8, "training_size": 1000},
    )
    quantized_info = quantized.get_performance_info()
    assert set(quantized_info) - set(info) == {
        "quantization_compression",
        "quantization_accuracy_impact",
    }
    assert quantized_info["quantization_compression"] == "16.0x"

    # Product quantization scores against codes that approximate each vector,
    # so its recall is below that of the same data unquantized. Only
    # quantized_with_raw can rerank against the raw vectors, so the two modes
    # report different impacts.
    assert quantized_info["quantization_accuracy_impact"] == (
        "large_recall_loss_no_rerank_available")

    with pytest.warns(UserWarning, match="keeps a raw vector for every record"):
        with_raw = vdb.create(
            "hnsw",
            dim=16,
            quantization_config={"type": "pq", "subvectors": 4, "bits": 8,
                                 "training_size": 1000,
                                 "storage_mode": "quantized_with_raw"},
        )
    assert with_raw.get_performance_info()["quantization_accuracy_impact"] == (
        "large_recall_loss_unless_reranked")

# ------------------------------------------------------------
# Test 93: HNSWIndex cannot be constructed directly
# ------------------------------------------------------------
def test_hnsw_index_has_no_public_constructor():
    """The class is importable and uninstantiable.

    It carries no #[new], so no import path builds an index around the rules
    the Python factory applies. The class is exported so isinstance checks and
    return annotations work.
    """
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4)

    assert isinstance(index, HNSWIndex)

    # CPython raises this refusal itself and words it its own way, since the
    # class is built from a type spec carrying no tp_new. The exception type,
    # the refusal and the two call shapes are what the assertions below hold.
    with pytest.raises(TypeError, match="cannot create .*HNSWIndex"):
        HNSWIndex(dim=4, space="cosine", m=16, ef_construction=200, expected_size=10)

    with pytest.raises(TypeError, match="cannot create .*HNSWIndex"):
        HNSWIndex(4, "cosine", 16, 200, 10)

    # The registry holds no constructor for a caller who finds it.
    assert not hasattr(VectorDatabase, "_index_constructors")
    assert VectorDatabase._index_types["hnsw"]
    assert isinstance(VectorDatabase._index_types["hnsw"], str)

# ------------------------------------------------------------
# Test 94: every exported name resolves at package level
# ------------------------------------------------------------
def test_public_exports():
    """Every name in __all__ resolves at package level, so the README logging
    recipe runs.

    shutdown_logging is defined in logging_config.py, and the other logging
    names come from the #[pyfunction] attributes in
    bindings/python/src/logging.rs.
    """
    assert zeusdb_vector_database.__all__ == [
        "AddResult",
        "HNSWIndex",
        "VectorDatabase",
        "__version__",
        "init_file_logging",
        "init_logging",
        "is_logging_initialized",
        "shutdown_logging",
    ]

    for name in zeusdb_vector_database.__all__:
        assert hasattr(zeusdb_vector_database, name), name

    assert isinstance(zeusdb_vector_database.HNSWIndex, type)
    assert isinstance(zeusdb_vector_database.AddResult, type)
    assert isinstance(zeusdb_vector_database.VectorDatabase, type)
    assert isinstance(zeusdb_vector_database.__version__, str)

    for name in ("init_logging", "init_file_logging", "is_logging_initialized",
                 "shutdown_logging"):
        assert callable(getattr(zeusdb_vector_database, name)), name

    # The types are the ones the API really hands back.
    vdb = VectorDatabase()
    index = vdb.create("hnsw", dim=4)
    result = index.add({"id": "a", "values": [0.1, 0.2, 0.3, 0.4]})
    assert isinstance(index, zeusdb_vector_database.HNSWIndex)
    assert isinstance(result, zeusdb_vector_database.AddResult)

    # is_logging_initialized answers without side effects and reports a bool.
    assert isinstance(zeusdb_vector_database.is_logging_initialized(), bool)

@pytest.mark.parametrize("name", ["AddResult", "HNSWIndex"])
def test_an_exported_class_carries_the_module_and_the_name_it_is_imported_by(name):
    """repr(), help() and pickle place a class by its module and its name, so
    the two lead back to the class that the package exports."""
    exported = getattr(zeusdb_vector_database, name)
    assert (exported.__module__, exported.__qualname__) == ("zeusdb_vector_database", name)
    assert repr(exported) == f"<class 'zeusdb_vector_database.{name}'>"
    assert getattr(sys.modules[exported.__module__], exported.__qualname__) is exported


_COPIES = {f"pickle protocol {protocol}": functools.partial(pickle.dumps, protocol=protocol)
           for protocol in range(pickle.HIGHEST_PROTOCOL + 1)}
_COPIES |= {"copy": copy.copy, "deepcopy": copy.deepcopy}


@pytest.mark.parametrize("name", ["AddResult", "HNSWIndex"])
@pytest.mark.parametrize("way", _COPIES)
def test_an_index_and_an_add_result_raise_where_pickle_or_copy_takes_them(way, name):
    """Each protocol of pickle and both functions of copy raise the TypeError
    that Python has for an object they cannot take, and the class itself still
    pickles."""
    index = VectorDatabase().create("hnsw", dim=2)
    result = index.add({"id": "a", "values": [0.1, 0.2]})
    given = {"AddResult": result, "HNSWIndex": index}[name]
    with pytest.raises(TypeError) as raised:
        _COPIES[way](given)
    assert str(raised.value) == f"cannot pickle 'zeusdb_vector_database.{name}' object"
    assert _COPIES[way](type(given))

# ------------------------------------------------------------
# Test 95: m has a lower bound
# ------------------------------------------------------------
def test_m_lower_bound():
    """m below 2 builds a degenerate graph and is refused.

    Zero gives every node zero neighbour capacity. One is worse than it looks:
    the layer scale is 1 / ln(m), which is infinity at 1, so every point
    overflows the layer cap and is redispatched uniformly across all 16 layers
    rather than following the exponential distribution. Both are refused, and
    the message says why.
    """
    vdb = VectorDatabase()

    for bad in (0, 1):
        with pytest.raises(ValueError, match="m must be at least 2"):
            vdb.create("hnsw", dim=4, m=bad)

    with pytest.raises(ValueError, match="scale of 1 / ln"):
        vdb.create("hnsw", dim=4, m=1)

    # Two is the smallest value that is accepted, and it works.
    index = vdb.create("hnsw", dim=4, m=2, expected_size=10)
    index.add({"id": "a", "values": [0.1, 0.2, 0.3, 0.4]})
    assert index.get_vector_count() == 1
    assert index.get_stats()["m"] == "2"

# ------------------------------------------------------------
# Test 96: max_training_vectors is enforced in Rust, not only in Python
# ------------------------------------------------------------
def test_max_training_vectors_floor():
    """A max below the threshold produces an index that can never train.

    The rule is enforced in the Rust builder that both paths go through, which
    is what _build_rust asserts.
    """
    vdb = VectorDatabase()

    with pytest.raises(ValueError, match="must be >= training_size"):
        vdb.create(
            "hnsw",
            dim=16,
            quantization_config={
                "type": "pq",
                "subvectors": 4,
                "bits": 8,
                "training_size": 2000,
                "max_training_vectors": 1500,
            },
        )

    with pytest.raises(ValueError, match="must be >= training_size"):
        _build_rust(
            dim=16,
            quantization_config={
                "type": "pq",
                "subvectors": 4,
                "bits": 8,
                "training_size": 2000,
                "max_training_vectors": 1500,
            },
        )

    # Equal is accepted, which is the boundary the rule names.
    index = vdb.create(
        "hnsw",
        dim=16,
        quantization_config={
            "type": "pq",
            "subvectors": 4,
            "bits": 8,
            "training_size": 2000,
            "max_training_vectors": 2000,
        },
    )
    assert index.get_quantization_info()["max_training_vectors"] == 2000

# ------------------------------------------------------------
# Test 97: the subvector rules are enforced in Rust as well as in Python
# ------------------------------------------------------------
@pytest.mark.parametrize("subvectors,message", [
    (0, "positive integer"),
    (32, "cannot exceed dimension"),
    (7, "must divide dimension"),
])
def test_subvector_rules(subvectors, message):
    """Python keeps the friendlier message and Rust holds the rule.

    Python rejects first, so create() reports the Python message. The Rust
    builder is checked separately, because it is the layer that has to hold
    when the Python factory is not in the path.
    """
    vdb = VectorDatabase()

    with pytest.raises(ValueError):
        vdb.create(
            "hnsw",
            dim=16,
            quantization_config={
                "type": "pq",
                "subvectors": subvectors,
                "bits": 8,
                "training_size": 1000,
            },
        )

    with pytest.raises(ValueError, match=message):
        _build_rust(
            dim=16,
            quantization_config={
                "type": "pq",
                "subvectors": subvectors,
                "bits": 8,
                "training_size": 1000,
            },
        )

# ------------------------------------------------------------
# Test 98: the default m scales with expected_size
# ------------------------------------------------------------
@pytest.mark.parametrize("expected_size,expected_m", [
    (1, 16),
    (1_000, 16),
    (10_000, 16),
    (25_000, 16),          # the largest size the default m of 16 covers
    (25_001, 32),
    (100_000, 32),
    (1_000_000, 32),
    (100_000_000, 32),     # the ladder stops at 32
])
def test_default_m_scales_with_expected_size(expected_size, expected_m):
    """The default m is 16 up to an expected_size of 25,000 and 32 above it.

    m is the parameter that has to scale, and expected_size is the size the
    user already declares.

    The expression is checked directly rather than through create() for every
    size. The sizes that are built are checked below.
    """
    assert VectorDatabase._default_m(expected_size) == expected_m


@pytest.mark.parametrize("expected_size,expected_m", [
    (1_000, 16),
    (25_000, 16),
    (25_001, 32),
    (50_000, 32),
])
def test_scaled_default_m_reaches_the_built_index(expected_size, expected_m):
    """The ladder is applied by create(), not merely computed by it."""
    index = VectorDatabase().create("hnsw", dim=4, expected_size=expected_size)
    assert index.get_stats()["m"] == str(expected_m)
    assert f"m={expected_m}," in index.info()

# ------------------------------------------------------------
# Test 99: an explicit m still wins, and the ladder never leaves the valid range
# ------------------------------------------------------------
def test_explicit_m_overrides_the_scaled_default():
    """The scaled default is a default, not a policy applied over the caller."""
    vdb = VectorDatabase()

    # Below the ladder, above it, and at both ends of the valid range, on the
    # side of the threshold where the default would otherwise answer 32.
    for m in (2, 8, 16, 48, 256):
        index = vdb.create("hnsw", dim=4, m=m, expected_size=30_000)
        assert index.get_stats()["m"] == str(m)

    # The ladder never produces a value outside the bounds for any
    # expected_size the Rust layer accepts.
    with pytest.raises(ValueError, match="m must be at least 2"):
        vdb.create("hnsw", dim=4, m=0, expected_size=30_000)
    with pytest.raises(ValueError, match="less than or equal to 256"):
        vdb.create("hnsw", dim=4, m=257, expected_size=10)

    # An index created with no expected_size takes the default of 10,000, and
    # so m 16.
    assert vdb.create("hnsw", dim=4).get_stats()["m"] == "16"

    # A non-integer expected_size is left for the Rust layer to reject, rather
    # than failing inside the ladder with a worse message.
    assert VectorDatabase._default_m("large") == 16
    assert VectorDatabase._default_m(True) == 16
    with pytest.raises(TypeError):
        vdb.create("hnsw", dim=4, expected_size="large")


# ------------------------------------------------------------
# Test 19: The neighbour selection heuristic warning
# ------------------------------------------------------------
@contextlib.contextmanager
def _no_user_warning():
    """A context in which any UserWarning becomes a failure."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def test_neighbour_selection_heuristic_warning():
    """`create()` warns exactly where `ef_construction` is not above `2 * m`.

    The heuristic in `select_neighbours` is skipped when the candidate list is
    no longer than the neighbour budget, which is `2 * m` at layer zero, and
    the candidate list is exactly `ef_construction` long on any index holding
    more records than that. The threshold is therefore exact and the warning
    carries no margin, which is what the pairs at 64 and 65 assert.
    """
    vdb = VectorDatabase()

    # The scaling default produces two values of m and nothing else, so those
    # two are the whole of what the default ef_construction has to clear.
    produced = {VectorDatabase._default_m(size)
                for size in (1, 10, 1_000, 24_999, 25_000, 25_001,
                             50_000, 1_000_000, 100_000_000)}
    assert produced == {16, 32}
    assert all(200 > 2 * m for m in produced)

    # And no default combination reaches it in practice either.
    with _no_user_warning():
        for expected_size in (1, 10, 10_000, 25_000, 25_001, 1_000_000):
            vdb.create("hnsw", dim=4, expected_size=expected_size)
        vdb.create("hnsw", dim=4)

    # Exactly at the budget it fires, and one above it does not.
    with pytest.warns(UserWarning,
                      match=r"ef_construction=64 is not greater than 2\*m=64"):
        vdb.create("hnsw", dim=4, m=32, ef_construction=64)
    with _no_user_warning():
        vdb.create("hnsw", dim=4, m=32, ef_construction=65)

    # The documented configuration that reaches it: a raised m with the
    # ef_construction default left alone. The message names the largest m that
    # leaves the heuristic running at that ef_construction.
    with pytest.warns(UserWarning, match=r"lower m to 99 or below"):
        vdb.create("hnsw", dim=4, m=100)
    with _no_user_warning():
        vdb.create("hnsw", dim=4, m=99)

    # Well below the budget it still fires, since the heuristic is skipped
    # there too.
    with pytest.warns(UserWarning, match=r"2\*m=512"):
        vdb.create("hnsw", dim=4, m=256)

    # Below the m floor of 2 there is no m that would run the heuristic, so
    # the message offers only the one remedy that exists.
    with pytest.warns(UserWarning) as caught:
        vdb.create("hnsw", dim=4, m=2, ef_construction=4)
    assert "Raise ef_construction above 4, to run it." in str(caught[0].message)
    assert "lower m" not in str(caught[0].message)

    # A pair the Rust layer rejects gets its real error and no warning.
    with _no_user_warning():
        with pytest.raises(ValueError, match="ef_construction must be positive"):
            vdb.create("hnsw", dim=4, ef_construction=0)
        with pytest.raises(ValueError, match="less than or equal to 256"):
            vdb.create("hnsw", dim=4, m=257)
        with pytest.raises(ValueError, match="m must be at least 2"):
            vdb.create("hnsw", dim=4, m=1)

    # The warning points at the caller's create() rather than inside the
    # factory, so a user sees their own line.
    with pytest.warns(UserWarning) as caught:
        vdb.create("hnsw", dim=4, m=100)
    assert caught[0].filename == __file__


def test_ef_construction_has_a_ceiling_and_the_ceiling_is_inclusive():
    """`ef_construction` has an upper bound, and the bound is inclusive.

    It sizes the two candidate heaps every insertion allocates, 8 bytes a slot,
    so an unbounded value lets the first add() ask for more memory than the
    process holds. The bound lives in the validator dim, m and expected_size
    share, so create(), rebuild() and load() refuse the same value with the
    same message.

    No subprocess here, unlike the dim case in test_hostile_files.py. create()
    never allocates from this value, so a broken bound creates an index rather
    than dying, and the raises below fail in-process.
    """
    vdb = VectorDatabase()
    with pytest.raises(ValueError, match="ef_construction must be at most 4096, got 4097"):
        vdb.create("hnsw", dim=4, ef_construction=4097)
    with pytest.raises(ValueError, match="ef_construction must be at most 4096, got 1099511627776"):
        vdb.create("hnsw", dim=4, ef_construction=1 << 40)
    index = vdb.create("hnsw", dim=4, ef_construction=4096, expected_size=4)
    assert index.ef_construction == 4096
    index.add({"ids": ["a"], "embeddings": [[1.0, 0.0, 0.0, 0.0]]})
    assert len(index) == 1


# ------------------------------------------------------------
# create() raises what the factory raises
# ------------------------------------------------------------
@pytest.mark.parametrize("kwargs,klass,words", [
    ({"dim": 4, "m": 1}, ValueError, "m must be at least 2, got 1."),
    ({"dim": 4, "space": "hamming"}, ValueError,
     "Unsupported space: 'hamming'. Supported spaces: 'cosine', 'l2', 'l1', 'dot'"),
    ({"dim": 0}, ValueError, "dim must be positive, got 0"),
    ({"dim": "four"}, TypeError, "'str' object cannot be interpreted as an integer"),
    ({"dim": 32, "m": "16", "expected_size": 2000,
      "quantization_config": {"type": "pq", "training_size": 1000}},
     TypeError, "'str' object cannot be interpreted as an integer"),
    ({"dim": 4, "ef_construction": 0}, ValueError, "ef_construction must be positive, got 0"),
    ({"dim": 4, "expected_size": 10**9}, ValueError,
     "expected_size must be at most 100000000, got 1000000000."),
    ({"dim": 4, "indexed_fields": ["$and"]}, ValueError, 'indexed_fields names "$and"'),
    ({"dim": 4, "sparse": {"unlink": "sometimes"}}, ValueError,
     "sparse['unlink'] must be 'lazy', 'strand' or 'eager', got 'sometimes'"),
    ({"dim": 8, "space": "dot", "quantization_config": {"type": "pq", "subvectors": 2}},
     ValueError, "space='dot' cannot be product quantized."),
    ({"dim": 4, "colour": "red"}, TypeError, "unexpected keyword argument 'colour'"),
])
def test_create_raises_what_the_factory_raises(kwargs, klass, words):
    """Every refusal reaches the caller in the factory's class and words, with
    no prefix naming the factory and no exception beneath it, and an unknown
    space is a ValueError as every other rule of the declaration is."""
    with pytest.raises(klass) as raised:
        VectorDatabase().create("hnsw", **kwargs)
    assert type(raised.value) is klass
    assert words in str(raised.value)
    assert not str(raised.value).startswith("Failed to create")
    assert raised.value.__cause__ is None


@pytest.mark.parametrize("name", ["dim", "m", "ef_construction", "expected_size"])
def test_create_refuses_a_negative_count_by_name(name):
    """A negative count is a value outside the range, refused with ValueError
    naming it."""
    kwargs = {"dim": 4, name: -3}
    with pytest.raises(ValueError) as raised:
        VectorDatabase().create("hnsw", **kwargs)
    assert str(raised.value) == f"{name} cannot be negative, got -3"
    with pytest.raises(ValueError) as raised:
        _create_hnsw_index(**{"dim": 4, "space": "l2", "m": 8, "ef_construction": 50,
                              "expected_size": 10, name: -3})
    assert str(raised.value) == f"{name} cannot be negative, got -3"


def test_the_factory_docstrings_say_what_it_raises():
    """`create()` names the classes it raises, and the field list check names
    the rules it checks rather than every rule."""
    create_doc = VectorDatabase.create.__doc__
    assert "TypeError: If ``dim`` is missing" in create_doc
    assert "RuntimeError: If index creation fails due to backend validation" not in create_doc
    fields_doc = VectorDatabase._validate_indexed_fields.__doc__
    assert "Every rule a declared field list has to satisfy" not in fields_doc
    assert "held to their rules by the Rust constructor" in fields_doc
    from zeusdb_vector_database import _engine
    assert "load(path, tokenizer=None)" not in _engine._load_index.__doc__
    assert "Useful for determining whether to set" not in _engine.is_logging_initialized.__doc__


def test_the_create_docstring_says_what_a_product_quantized_space_raises():
    """`create()` says that a 'pq' configuration goes with 'cosine' or 'l2',
    and that two settings that do not go together raise ValueError, as 'dot'
    and 'l1' do beside it. It cites no measurement."""
    create_doc = " ".join(VectorDatabase.create.__doc__.split())
    assert '``"pq"`` for product quantization, with ``"cosine"`` or ``"l2"``' in create_doc
    assert "or two settings do not go together" in create_doc
    assert "the README records both measurements" not in create_doc
    for space in ("dot", "l1"):
        with pytest.raises(ValueError):
            VectorDatabase().create("hnsw", dim=8, space=space, quantization_config={"type": "pq"})


def test_create_gives_its_warnings_only_once_the_index_is_built():
    """A create() the engine refuses raises its refusal and gives no warning,
    and one it builds gives its warnings, in the order its checks run, each at
    the caller's line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        VectorDatabase().create("hnsw", dim=8, m=100, space="l2", quantization_config={"type": "pq"})
    assert [(w.category, w.filename, w.lineno) for w in caught] == [(UserWarning, __file__, line)] * 2
    assert str(caught[0].message).startswith("ef_construction=200 is not greater than 2*m=200")
    assert str(caught[1].message).startswith("This quantization configuration will use more memory")

    refused = [
        ({"space": "l1", "quantization_config": {"type": "pq"}},
         "space='l1' cannot be product quantized"),
        ({"space": "dot", "quantization_config": {"type": "pq"}},
         "space='dot' cannot be product quantized"),
        ({"space": "unknown", "quantization_config": {"type": "pq"}},
         "Unsupported space: 'unknown'"),
        ({"quantization_config": {"type": "pq"}, "sparse": {"weighting": "nothing"}},
         "sparse['weighting'] must be 'dot', 'bm25' or a dict"),
        ({"space": "unknown", "expected_size": 500, "quantization_config": {"type": "int8"}},
         "Unsupported space: 'unknown'"),
        ({"m": 100, "space": "unknown"}, "Unsupported space: 'unknown'"),
        ({"m": 100, "sparse": {"weighting": "nothing"}},
         "sparse['weighting'] must be 'dot', 'bm25' or a dict"),
    ]
    warned = []
    for kwargs, refusal in refused:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=re.escape(refusal)):
                VectorDatabase().create("hnsw", dim=8, **kwargs)
        warned += [f"{refusal}: {str(w.message)[:60]}" for w in caught]
    assert warned == []


# ------------------------------------------------------------
# An index_type that is not a string
# ------------------------------------------------------------
@pytest.mark.parametrize("index_type", [1, 1.5, b"hnsw", ["hnsw"], None, False, object()],
                         ids=["int", "float", "bytes", "list", "None", "False", "object"])
def test_an_index_type_that_is_not_a_string_raises_type_error(index_type):
    """A parameter of the wrong type raises TypeError, as the docstring says,
    and an index_type that is not a str is one, None among them."""
    with pytest.raises(TypeError) as refusal:
        VectorDatabase().create(index_type, dim=4)
    assert str(refusal.value) == (
        f"index_type must be a str such as 'hnsw', got {type(index_type).__name__}.")


# ------------------------------------------------------------
# A value the engine refuses, beside a quantization config
# ------------------------------------------------------------
def engine_refusal(**arguments):
    """What create() raises for `arguments` with no quantization config,
    being the engine's own refusal."""
    with pytest.raises((ValueError, TypeError)) as refusal:
        VectorDatabase().create("hnsw", **arguments)
    return refusal.type, str(refusal.value)


@pytest.mark.parametrize("config", [{"type": "pq"}, {"type": "pq", "subvectors": 8}],
                         ids=["derived", "given"])
@pytest.mark.parametrize("dim", [-3, 0, 65_537, "4"], ids=["negative", "zero", "above", "str"])
def test_a_dim_the_engine_refuses_raises_its_refusal_alone_beside_a_pq_config(dim, config):
    """The rules a product quantized config derives from dim stand aside for
    a dim the engine refuses, so the caller reads the engine's refusal of
    dim, and no warning, whatever the config."""
    expected = engine_refusal(dim=dim)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises((ValueError, TypeError)) as refusal:
            VectorDatabase().create("hnsw", dim=dim, quantization_config=dict(config))
    assert (refusal.type, str(refusal.value)) == expected
    assert [str(w.message) for w in caught] == []


@pytest.mark.parametrize("config", [{"type": "pq", "subvectors": 4}, {"type": "int8"}],
                         ids=["pq", "int8"])
@pytest.mark.parametrize("expected_size", [-5, 0], ids=["negative", "zero"])
def test_an_expected_size_the_engine_refuses_raises_its_refusal_alone(expected_size, config):
    """A training size warning stands aside for an expected_size the engine
    refuses, so the caller reads the engine's refusal of it and no warning."""
    expected = engine_refusal(dim=8, expected_size=expected_size)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refusal:
            VectorDatabase().create("hnsw", dim=8, expected_size=expected_size,
                                    quantization_config=dict(config))
    assert (refusal.type, str(refusal.value)) == expected
    assert [str(w.message) for w in caught] == []


# ------------------------------------------------------------
# An argument of the wrong type raises TypeError
# ------------------------------------------------------------
@pytest.mark.parametrize("kwargs, words", [
    ({"indexed_fields": 5}, "indexed_fields must be a list of metadata field names, got int."),
    ({"indexed_fields": [5]},
     "indexed_fields must hold field names as strings, but it holds 5, of type int."),
    ({"indexed_fields": "lang"},
     "indexed_fields must be a list of field names, not a single string. Pass "
     "indexed_fields=['lang'] to declare one field."),
    ({"quantization_config": 5}, "quantization_config must be a dictionary"),
    ({"quantization_config": {"type": "pq", 1: 2}},
     "quantization_config must have str keys, but it holds the key 1, of type int."),
    ({"quantization_config": {"type": "int8", ("a",): 2}},
     "quantization_config must have str keys, but it holds the key ('a',), of type tuple."),
], ids=["fields-int", "fields-holding-an-int", "fields-str", "config-int", "pq-key-int",
        "int8-key-tuple"])
def test_an_argument_of_the_wrong_type_raises_type_error(kwargs, words):
    """A parameter of the wrong type raises TypeError, as the docstring says:
    a field list that is not a list of str, a quantization config that is
    not a dict and a config key that is not a str."""
    with pytest.raises(TypeError) as refusal:
        VectorDatabase().create("hnsw", dim=8, **kwargs)
    assert str(refusal.value) == words


# ------------------------------------------------------------
# An integer of any type is read as the Python integer it holds
# ------------------------------------------------------------
class _Whole:
    """An integer that Python reads through `__index__` alone."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


INTEGERS = [np.int64, np.int32, np.uint32, _Whole]


def built(**arguments):
    """What create() builds from `arguments` and says of it: the declared
    integers, the quantization settings and the words of each warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = VectorDatabase().create("hnsw", **{"dim": 64, **arguments})
    declared = (index.dim, index.m, index.ef_construction, index.expected_size)
    return declared, index.get_quantization_info(), [str(w.message) for w in caught]


@pytest.mark.parametrize("integer", INTEGERS)
@pytest.mark.parametrize("arguments, warned", [
    ({"expected_size": 30_000}, None),
    ({"m": 40, "ef_construction": 64}, "is not greater than 2*m=80"),
    ({"m": 100}, "is not greater than 2*m=200"),
    ({"dim": 1536, "quantization_config": {"type": "pq"}}, None),
    ({"expected_size": 500, "quantization_config": {"type": "pq", "training_size": 1000}},
     "training will never trigger"),
    ({"expected_size": 500, "quantization_config": {"type": "int8", "training_size": 1000}},
     "training will never trigger"),
    ({"expected_size": 2000, "quantization_config": {"type": "pq", "training_size": 1000}},
     "more memory than an unquantized index"),
    ({"dim": 1536, "expected_size": 100_000,
      "quantization_config": {"type": "pq", "subvectors": 512, "bits": 8, "training_size": 2000,
                              "max_training_vectors": 3000}},
     "Large fixed quantization memory"),
    ({"quantization_config": {"type": "int8", "training_size": 2000,
                              "max_training_vectors": 3000}}, None),
], ids=["default-m", "m-and-ef", "m", "dim-beside-pq", "never-trains-pq", "never-trains-int8",
        "memory", "pq-settings", "int8-settings"])
def test_create_reads_an_integer_of_any_type_as_the_integer_it_holds(integer, arguments, warned):
    """An integer argument of create(), and an integer of a quantization
    config, given as a NumPy integer or as any other type that Python reads
    as an integer, builds the index and gives the warnings that the same
    Python integer does, and leaves the caller's config as it was."""
    def given(value):
        if isinstance(value, dict):
            return {key: given(held) for key, held in value.items()}
        return integer(value) if isinstance(value, int) else value

    expected = built(**arguments)
    config = given(arguments.get("quantization_config"))
    held = dict(config) if config else None
    others = {key: given(value) for key, value in arguments.items()
              if key != "quantization_config"}
    assert built(**others, quantization_config=config) == expected
    assert config == held
    assert ([warned in message for message in expected[2]] == [True]) if warned else not expected[2]


@pytest.mark.parametrize("setting, value", [
    ("subvectors", 16), ("bits", 4), ("training_size", 2000), ("max_training_vectors", 20_000)])
def test_a_quantization_setting_takes_an_integer_of_any_type_and_nothing_else(setting, value):
    """A setting takes an integer of any type, and a float that is whole, a
    NumPy bool, a str and an array are refused with ValueError naming the
    setting and the value, with no warning."""
    def built_with(given):
        return built(quantization_config={"type": "pq", setting: given})

    for integer in INTEGERS:
        assert built_with(integer(value)) == built_with(value)
    for given in (float(value), np.float64(value), np.bool_(True), str(value), np.array([value])):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=f"^{setting} must be an? .*integer") as refusal:
                VectorDatabase().create("hnsw", dim=64,
                                        quantization_config={"type": "pq", setting: given})
        assert str(given) in str(refusal.value)
        assert caught == []


def test_a_numpy_bool_for_dim_is_read_by_the_engine_alone():
    """create() answers a NumPy bool given for dim as the engine reads it, an
    integer under a NumPy whose bool has an __index__ and a TypeError under any
    other, and no check of a quantization config adds a warning."""
    def answer(**arguments):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                read = VectorDatabase().create("hnsw", dim=np.bool_(True), **arguments).dim
            except TypeError as refusal:
                read = str(refusal)
        return read, [str(w.message) for w in caught if w.category is DeprecationWarning]

    assert answer(quantization_config={"type": "pq", "training_size": 1000}) == answer()


# ------------------------------------------------------------
# The parameters of create()
# ------------------------------------------------------------
def test_an_unknown_keyword_is_refused_in_the_name_of_create():
    """A keyword create() does not take raises TypeError naming create() and
    the keyword, and nothing is built."""
    for keyword in ("colour", "efConstruction", "metadata", "_dim"):
        with pytest.raises(TypeError) as refusal:
            VectorDatabase().create("hnsw", dim=4, **{keyword: 1})
        assert str(refusal.value).startswith(
            f"VectorDatabase.create() got an unexpected keyword argument '{keyword}'")


def test_the_signature_of_create_shows_every_parameter_and_its_default():
    """inspect.signature() lists the parameters of create(), each with the
    default that an index built without it takes. `dim` has none, and `m`
    follows expected_size, so both show None."""
    parameters = dict(inspect.signature(VectorDatabase.create).parameters)
    del parameters["self"]
    assert {name: parameter.default for name, parameter in parameters.items()} == {
        "index_type": "hnsw", "quantization_config": None, "dim": None, "space": "cosine",
        "m": None, "ef_construction": 200, "expected_size": 10000, "indexed_fields": None,
        "sparse": None}
    assert [name for name, parameter in parameters.items()
            if parameter.kind is not inspect.Parameter.KEYWORD_ONLY] == [
        "index_type", "quantization_config"]
    index = VectorDatabase().create(dim=4)
    assert (index.space, index.m, index.ef_construction, index.expected_size) == (
        "cosine", 16, 200, 10000)


def test_a_dim_and_an_m_of_none_are_the_argument_left_out():
    """None is what create() shows as the default of `dim` and `m`, so None
    given for either is read as the argument left out."""
    with pytest.raises(TypeError) as left_out:
        VectorDatabase().create("hnsw")
    with pytest.raises(TypeError) as given:
        VectorDatabase().create("hnsw", dim=None)
    assert str(given.value) == str(left_out.value)
    assert VectorDatabase().create("hnsw", dim=4, m=None).m == 16
    assert VectorDatabase().create("hnsw", dim=4, m=None, expected_size=30_000).m == 32


# ------------------------------------------------------------
# An integer Python cannot write is named by its count of bits
# ------------------------------------------------------------
HUGE = 10 ** 5000


def _pq(**keys):
    return {"type": "pq", "subvectors": 2, **keys}


@pytest.mark.parametrize("kwargs, refused, words", [
    ({"indexed_fields": [HUGE]}, TypeError,
     "indexed_fields must hold field names as strings, but it holds a name of type int."),
    ({"quantization_config": {HUGE: 1, "type": "pq"}}, TypeError,
     "quantization_config must have str keys, but it holds a key of type int."),
    ({"quantization_config": {"type": HUGE}}, ValueError,
     "Unsupported quantization type: an integer of 16610 bits. Supported types: 'pq' and "
     "'int8'."),
    ({"quantization_config": _pq(subvectors=-HUGE)}, ValueError,
     "subvectors must be a positive integer, got an integer of 16610 bits"),
    ({"quantization_config": _pq(subvectors=HUGE)}, ValueError,
     "subvectors (an integer of 16610 bits) must divide dimension (8) evenly. Consider using "
     "subvectors: 1, 2, 4, 8"),
    ({"quantization_config": _pq(bits=HUGE)}, ValueError,
     "bits must be an integer between 1 and 8, got an integer of 16610 bits"),
    ({"quantization_config": _pq(training_size=-HUGE)}, ValueError,
     "training_size must be at least 1000 for stable k-means clustering, got an integer of 16610 "
     "bits"),
    ({"quantization_config": _pq(max_training_vectors=-HUGE)}, ValueError,
     "max_training_vectors (an integer of 16610 bits) must be >= training_size (10000)"),
    ({"quantization_config": _pq(training_size=HUGE, max_training_vectors=2000)}, ValueError,
     "max_training_vectors (2000) must be >= training_size (an integer of 16610 bits)"),
    ({"quantization_config": _pq(storage_mode=HUGE)}, ValueError,
     "Invalid storage_mode: an integer of 16610 bits. Supported modes: quantized_only, "
     "quantized_with_raw"),
    ({"quantization_config": {"type": "int8", "scale": HUGE}}, ValueError,
     "scale must be 'per_dimension', got an integer of 16610 bits. A scalar quantized index "
     "holds one scale a dimension, fitted as the largest magnitude seen in that dimension over "
     "the training sample divided by 127."),
    ({"quantization_config": {"type": "int8", "training_size": -HUGE}}, ValueError,
     "training_size must be at least 1000, got an integer of 16610 bits"),
    ({"quantization_config": {"type": "int8", "max_training_vectors": -HUGE}}, ValueError,
     "max_training_vectors (an integer of 16610 bits) must be >= training_size (10000)"),
    ({"quantization_config": {"type": "int8", "storage_mode": HUGE}}, ValueError,
     "Invalid storage_mode: an integer of 16610 bits. Under type 'int8' the one mode is "
     "quantized_only"),
    ({"sparse": {"lazy_threshold_percent": HUGE}}, ValueError,
     "sparse['lazy_threshold_percent'] must be between 0 and 100, got an integer of 16610 bits"),
    ({"sparse": {"weighting": {"type": "bm25", "k1": HUGE}}}, ValueError,
     "The sparse space declaration could not be read: the value at key 'weighting', key 'k1' is "
     "an integer of 16610 bits, outside the integers from -2^63 to 2^63 - 1 that a sparse space "
     "declaration reads, so give a value that field takes."),
], ids=["field-name", "config-key", "config-type", "pq-subvectors-negative", "pq-subvectors",
        "pq-bits", "pq-training-size", "pq-max-training-vectors", "pq-training-size-past-max",
        "pq-storage-mode", "int8-scale", "int8-training-size", "int8-max-training-vectors",
        "int8-storage-mode", "sparse-lazy-threshold-percent", "sparse-weighting-k1"])
def test_an_integer_python_cannot_write_is_named_by_its_count_of_bits(kwargs, refused, words):
    """A refusal of create() that names an integer the caller passed names it
    as Python writes it, or by its count of bits where Python's limit on the
    digits of an integer string stops it writing it, and a key or a field
    name of that kind by its type, so the words are the package's whatever
    the size, and nothing is left as an exception the interpreter could not
    raise."""
    unraisable = []
    hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(refused) as refusal:
                VectorDatabase().create("hnsw", dim=8, **kwargs)
    finally:
        sys.unraisablehook = hook
    assert str(refusal.value) == words
    assert unraisable == []


@pytest.mark.parametrize("config, words", [
    ({"type": 2 ** 70},
     "Unsupported quantization type: '1180591620717411303424'. Supported types: 'pq' and 'int8'."),
    (_pq(storage_mode="Raw"),
     "Invalid storage_mode: 'raw'. Supported modes: quantized_only, quantized_with_raw"),
    ({"type": "int8", "scale": 2 ** 70},
     "scale must be 'per_dimension', got '1180591620717411303424'. A scalar quantized index "
     "holds one scale a dimension, fitted as the largest magnitude seen in that dimension over "
     "the training sample divided by 127."),
    ({"type": "int8", "storage_mode": "Sideways"},
     "Invalid storage_mode: 'sideways'. Under type 'int8' the one mode is quantized_only"),
], ids=["config-type", "pq-storage-mode", "int8-scale", "int8-storage-mode"])
def test_a_setting_python_can_write_keeps_its_quotes(config, words):
    """The refusals of a quantization type, a storage mode and a scale quote
    a value Python can write, lower cased as the setting is read, and name an
    integer Python cannot write by its count of bits with no quotes."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, quantization_config=config)
    assert str(refusal.value) == words


@pytest.mark.parametrize("config", [_pq(training_size=HUGE), {"type": "int8", "training_size": HUGE}],
                         ids=["pq", "int8"])
def test_a_training_size_python_cannot_write_raises_its_refusal_alone(config):
    """A training_size Python cannot write is past 64 bits, so the engine
    refuses it with OverflowError, as create() documents for such a value,
    and the call gives no warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(OverflowError):
            VectorDatabase().create("hnsw", dim=8, expected_size=10000, quantization_config=config)
    assert [str(w.message) for w in caught] == []


# ------------------------------------------------------------
# An integer Python cannot write is named by its count of bits at any depth
# ------------------------------------------------------------
def _holding_itself():
    held = [HUGE]
    held.append(held)
    return held


@pytest.mark.parametrize("held, written", [
    ([HUGE], "[an integer of 16610 bits]"),
    ((HUGE,), "(an integer of 16610 bits,)"),
    ({"held": HUGE}, "{'held': an integer of 16610 bits}"),
    ({HUGE: "held"}, "{an integer of 16610 bits: 'held'}"),
    ([("pq", {"held": [HUGE, 2]})], "[('pq', {'held': [an integer of 16610 bits, 2]})]"),
    (_holding_itself(), "[an integer of 16610 bits, [...]]"),
    ({HUGE}, "{an integer of 16610 bits}"),
    (frozenset({HUGE}), "frozenset({an integer of 16610 bits})"),
    (Fraction(HUGE), "a value Python cannot write as a string"),
], ids=["list", "tuple", "dict-value", "dict-key", "nested", "list-holding-itself", "set",
        "frozenset", "other-type"])
@pytest.mark.parametrize("config, words", [
    (lambda held: {"type": held},
     "Unsupported quantization type: {held}. Supported types: 'pq' and 'int8'."),
    (lambda held: _pq(subvectors=held), "subvectors must be a positive integer, got {held}"),
    (lambda held: _pq(bits=held), "bits must be an integer between 1 and 8, got {held}"),
    (lambda held: _pq(training_size=held),
     "training_size must be an integer, got {held}, of type {kind}."),
    (lambda held: _pq(max_training_vectors=held),
     "max_training_vectors must be an integer, got {held}, of type {kind}."),
    (lambda held: _pq(storage_mode=held),
     "Invalid storage_mode: {held}. Supported modes: quantized_only, quantized_with_raw"),
    (lambda held: {"type": "int8", "scale": held},
     "scale must be 'per_dimension', got {held}. A scalar quantized index holds one scale a "
     "dimension, fitted as the largest magnitude seen in that dimension over the training "
     "sample divided by 127."),
    (lambda held: {"type": "int8", "training_size": held},
     "training_size must be an integer, got {held}, of type {kind}."),
    (lambda held: {"type": "int8", "max_training_vectors": held},
     "max_training_vectors must be an integer, got {held}, of type {kind}."),
    (lambda held: {"type": "int8", "storage_mode": held},
     "Invalid storage_mode: {held}. Under type 'int8' the one mode is quantized_only"),
], ids=["config-type", "pq-subvectors", "pq-bits", "pq-training-size", "pq-max-training-vectors",
        "pq-storage-mode", "int8-scale", "int8-training-size", "int8-max-training-vectors",
        "int8-storage-mode"])
def test_an_integer_python_cannot_write_is_named_by_its_count_of_bits_wherever_it_sits(
        config, words, held, written):
    """A refusal of create() that writes a list, a tuple, a dict, a set or a
    frozenset names each integer Python cannot write that it holds, at any
    depth, by its count of bits, with the rest as repr() writes it, and names
    a value of any other type Python cannot write in words of its own, so
    none raises Python's own ValueError about its limit on integer
    strings."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, quantization_config=config(held))
    assert str(refusal.value) == words.format(held=written, kind=type(held).__name__)


# ------------------------------------------------------------
# A sparse declaration reads each value as itself or refuses it
# ------------------------------------------------------------
UNREADABLE = "The sparse space declaration could not be read: "
K1 = "key 'weighting', key 'k1'"
B = "key 'weighting', key 'b'"
BM25 = {"type": "bm25"}


def _outside(place, value):
    return (f"{UNREADABLE}the value at {place} is {value}, outside the integers from -2^63 to "
            f"2^63 - 1 that a sparse space declaration reads, so give a value that field takes.")


def _not_finite(place, value):
    return (f"{UNREADABLE}the value at {place} is {value}, a float that is not finite, which a "
            f"sparse space declaration does not read, so give a value that field takes.")


def _outside_percent(value):
    return f"sparse['lazy_threshold_percent'] must be between 0 and 100, got {value}"


def _percent_takes(name):
    return f"sparse['lazy_threshold_percent'] must be an integer between 0 and 100, got {name}"


def _unlink_takes(name):
    return f"sparse['unlink'] must be 'lazy', 'strand' or 'eager', got {name}"


def _weighting_takes(name):
    return ("sparse['weighting'] must be 'dot', 'bm25' or a dict "
            f"{{'type': 'bm25', 'k1': 1.2, 'b': 0.75}}, got {name}")


def _type_takes(name):
    return f"sparse['weighting']['type'] must be 'dot' or 'bm25', got {name}"


def _number(key, name):
    return f"sparse['weighting']['{key}'] must be a number, got {name}"


class _Named:
    """An object whose text names what the unlink field takes."""

    def __str__(self):
        return "eager"


class _Unwritable:
    """An object whose text Python cannot write."""

    def __str__(self):
        raise ValueError("no words")


class _Shown(str):
    """A str whose str() gives other text than its own characters."""

    def __new__(cls, value, shown):
        made = super().__new__(cls, value)
        made.shown = shown
        return made

    def __str__(self):
        return self.shown


@pytest.mark.parametrize("sparse, words", [
    ({"lazy_threshold_percent": 2 ** 1100}, _outside_percent(2 ** 1100)),
    ({"lazy_threshold_percent": -(2 ** 1100)}, _outside_percent(-(2 ** 1100))),
    ({"lazy_threshold_percent": HUGE}, _outside_percent("an integer of 16610 bits")),
    ({"weighting": {**BM25, "k1": 2 ** 1100}}, _outside(K1, 2 ** 1100)),
    ({"weighting": {**BM25, "k1": [2 ** 1100]}}, _number("k1", "list")),
    ({"unlink": 2 ** 1100}, _unlink_takes("int")),
    ({"unlink": HUGE}, _unlink_takes("int")),
    ({"lazy_threshold_percent": 2 ** 63}, _outside_percent(2 ** 63)),
    ({"lazy_threshold_percent": 2 ** 70}, _outside_percent(2 ** 70)),
    ({"lazy_threshold_percent": 2 ** 1023}, _outside_percent(2 ** 1023)),
    ({"lazy_threshold_percent": -(2 ** 63) - 1}, _outside_percent(-(2 ** 63) - 1)),
    ({"lazy_threshold_percent": np.uint64(2 ** 63)}, _outside_percent(2 ** 63)),
    ({"weighting": {**BM25, "k1": 2 ** 63}}, _outside(K1, 2 ** 63)),
    ({"weighting": {**BM25, "k1": 2 ** 200}}, _outside(K1, 2 ** 200)),
    ({"weighting": {**BM25, "b": 2 ** 63}}, _outside(B, 2 ** 63)),
    ({"unlink": 2 ** 70}, _unlink_takes("int")),
    ({"lazy_threshold_percent": float("inf")}, _percent_takes("float")),
    ({"weighting": {**BM25, "k1": float("inf")}}, _not_finite(K1, "inf")),
    ({"weighting": {**BM25, "k1": float("nan")}}, _not_finite(K1, "nan")),
    ({"weighting": {**BM25, "b": -float("inf")}}, _not_finite(B, "-inf")),
    ({"unlink": float("nan")}, _unlink_takes("float")),
    ({"weighting": float("nan")}, _weighting_takes("float")),
    ({"lazy_threshold_percent": (1, 2)}, _percent_takes("tuple")),
    ({"lazy_threshold_percent": {1, 2}}, _percent_takes("set")),
    ({"lazy_threshold_percent": b"10"}, _percent_takes("bytes")),
    ({"lazy_threshold_percent": 1 + 2j}, _percent_takes("complex")),
    ({"lazy_threshold_percent": np.complex128(1 + 2j)}, _percent_takes("complex128")),
    ({"weighting": {**BM25, "k1": np.complex64(1.5 + 2j)}}, _number("k1", "complex64")),
    ({"weighting": {**BM25, "b": np.clongdouble(0.5 + 2j)}}, _number("b", "clongdouble")),
    ({"lazy_threshold_percent": _Unwritable()}, _percent_takes("_Unwritable")),
    ({"weighting": {**BM25, "k1": (1.5,)}}, _number("k1", "tuple")),
    ({"unlink": b"lazy"}, _unlink_takes("bytes")),
    ({"unlink": ("lazy",)}, _unlink_takes("tuple")),
    ({"unlink": _Named()}, _unlink_takes("_Named")),
    ({"unlink": UserString("eager")}, _unlink_takes("UserString")),
    ({"weighting": UserString("bm25")}, _weighting_takes("UserString")),
    ({"weighting": {"type": UserString("bm25")}}, _type_takes("UserString")),
    ({"weighting": ("bm25",)}, _weighting_takes("tuple")),
    ({"unlink": _Shown("lazy\ud800", "eager")}, _unlink_takes("'lazy\\ud800'")),
    ({"weighting": _Shown("x\ud800", "bm25")}, _weighting_takes("'x\\ud800'")),
    ({"weighting": {"type": _Shown("x\ud800", "bm25")}}, _type_takes("'x\\ud800'")),
    ({"lazy_threshold_percent": _Shown("\ud800", "10")}, _percent_takes("_Shown")),
    ({"\ud800": 1},
     "sparse declares '\\ud800', which is not a field of a sparse space. The fields are name, "
     "weighting, unlink, lazy_threshold_percent and tokenizer."),
], ids=["lazy-past-a-float64", "lazy-negative-past-a-float64", "lazy-python-cannot-write",
        "k1-past-a-float64", "k1-list-past-a-float64", "unlink-past-a-float64",
        "unlink-python-cannot-write", "lazy-2-63", "lazy-2-70", "lazy-2-1023", "lazy-below-range",
        "lazy-numpy-uint64", "k1-2-63", "k1-2-200", "b-2-63", "unlink-2-70", "lazy-inf",
        "k1-inf", "k1-nan", "b-negative-inf", "unlink-nan", "weighting-nan", "lazy-tuple",
        "lazy-set", "lazy-bytes", "lazy-complex", "lazy-numpy-complex128", "k1-numpy-complex64",
        "b-numpy-clongdouble", "lazy-unwritable", "k1-tuple", "unlink-bytes",
        "unlink-tuple", "unlink-object", "unlink-userstring", "weighting-userstring",
        "type-userstring", "weighting-tuple", "unlink-shown-str", "weighting-shown-str",
        "type-shown-str", "lazy-shown-str", "key-surrogate"])
def test_a_sparse_declaration_names_a_value_it_cannot_read_where_it_sits(sparse, words):
    """A sparse declaration refuses with ValueError, in words of its own
    naming where the value sits, a float that is not finite and an integer
    outside -2^63 to 2^63 - 1 in the values of a weighting. An integer is
    named by its digits, or by its count of bits where Python cannot write
    it. A value of a type its field does not take is refused by the field and
    the type, whatever the value. A str value holding a lone surrogate is
    read by its own characters whatever text its class gives. A key of the
    declaration itself holding one is a key that is not a field. Nothing is
    left as an exception the interpreter could not raise."""
    unraisable = []
    hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        with pytest.raises(ValueError) as refusal:
            VectorDatabase().create("hnsw", dim=8, sparse=sparse)
    finally:
        sys.unraisablehook = hook
    assert str(refusal.value) == words
    assert unraisable == []


@pytest.mark.parametrize("sparse, words", [
    ({"unlink": "sometimes"}, _unlink_takes("'sometimes'")),
    ({"unlink": "Lazy"}, _unlink_takes("'Lazy'")),
    ({"unlink": "lazy\ud800"}, _unlink_takes("'lazy\\ud800'")),
    ({"weighting": "bm26"}, _weighting_takes("'bm26'")),
    ({"weighting": ""}, _weighting_takes("''")),
    ({"weighting": {"type": "it's", "k1": 1.5}}, _type_takes('"it\'s"')),
], ids=["unlink", "unlink-case", "unlink-surrogate", "weighting", "weighting-empty", "type"])
def test_a_name_the_sparse_index_does_not_know_is_refused_beside_those_it_takes(sparse, words):
    """An unlink, a weighting or the type of a weighting that names nothing
    the sparse index knows is refused with ValueError naming the place, the
    names it takes and the one given, and each name it takes builds an
    index."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse=sparse)
    assert str(refusal.value) == words
    for taken in ({"unlink": "lazy"}, {"unlink": "strand"}, {"unlink": "eager"},
                  {"weighting": "dot"}, {"weighting": "bm25"}, {"weighting": {"type": "dot"}},
                  {"weighting": {"type": "bm25", "k1": 1.2, "b": 0.75}}):
        assert VectorDatabase().create("hnsw", dim=8, sparse=taken).dim == 8


@pytest.mark.parametrize("sparse, words", [
    ({"lazy_threshold_percent": True}, _percent_takes("bool")),
    ({"lazy_threshold_percent": np.bool_(True)}, _percent_takes("bool")),
    ({"lazy_threshold_percent": 10.0}, _percent_takes("float")),
    ({"lazy_threshold_percent": "10"}, _percent_takes("str")),
    ({"lazy_threshold_percent": [10]}, _percent_takes("list")),
    ({"lazy_threshold_percent": {"percent": 10}}, _percent_takes("dict")),
    ({"lazy_threshold_percent": UserString("10")}, _percent_takes("UserString")),
    ({"weighting": {"type": 5}}, _type_takes("int")),
    ({"weighting": {"type": None, "k1": 1.5}}, _type_takes("NoneType")),
    ({"weighting": {"type": ["bm25"], "other": 1}}, _type_takes("list")),
    ({"weighting": {**BM25, "k1": "1.5"}}, _number("k1", "str")),
    ({"weighting": {**BM25, "k1": True}}, _number("k1", "bool")),
    ({"weighting": {**BM25, "b": np.bool_(False)}}, _number("b", "bool")),
    ({"weighting": {**BM25, "k1": None}}, _number("k1", "NoneType")),
    ({"weighting": {**BM25, "b": {"b": 0.5}}}, _number("b", "dict")),
    ({"weighting": {"b": "0.5", "type": "bm25", "k1": "1.5"}}, _number("b", "str")),
], ids=["lazy-bool", "lazy-numpy-bool", "lazy-float", "lazy-str", "lazy-list", "lazy-dict",
        "lazy-userstring", "type-int", "type-none", "type-list", "k1-str", "k1-bool",
        "b-numpy-bool", "k1-none", "b-dict", "first-of-two"])
def test_a_sparse_value_of_a_type_its_field_does_not_take_is_refused_by_its_place(sparse, words):
    """A lazy_threshold_percent takes an integer, the type of a weighting a
    str, and its k1 and b a number. A value of any other type is refused with
    ValueError naming the place, what it takes and the type given, with no
    warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refusal:
            VectorDatabase().create("hnsw", dim=8, sparse=sparse)
    assert str(refusal.value) == words
    assert caught == []


@pytest.mark.parametrize("key, refused, words", [
    (5, TypeError, "sparse['weighting'] keys must be strings, got int"),
    (None, TypeError, "sparse['weighting'] keys must be strings, got NoneType"),
    ("k1\ud800", ValueError,
     "sparse['weighting'] holds the key 'k1\\ud800', which weighting 'bm25' does not read. "
     "Weighting 'bm25' reads type, b and k1."),
], ids=["int", "none", "surrogate"])
def test_a_weighting_key_no_weighting_can_read_is_refused_by_name(key, refused, words):
    """A key of a weighting that is not a str is refused by its type, and one
    that holds a lone surrogate as a key the weighting does not read."""
    with pytest.raises(refused) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={"weighting": {**BM25, key: 1}})
    assert str(refusal.value) == words


@pytest.mark.parametrize("percent", [-(2 ** 63), -1, 101, 300, 2 ** 32, 2 ** 63 - 1,
                                     np.int64(101), np.uint16(300)],
                         ids=["smallest", "below", "above", "300", "2-32", "largest", "numpy-int64",
                              "numpy-uint16"])
def test_a_lazy_threshold_percent_outside_0_to_100_is_refused(percent):
    """lazy_threshold_percent is a share in percent, so create() refuses an
    integer outside 0 to 100 with ValueError naming it, and takes both ends."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={"lazy_threshold_percent": percent})
    assert str(refusal.value) == _outside_percent(percent)
    for taken in (0, 100):
        assert VectorDatabase().create("hnsw", dim=8, sparse={"lazy_threshold_percent": taken}).dim == 8


@pytest.mark.parametrize("field, value, words", [
    ("unlink", 5, _unlink_takes("int")),
    ("unlink", 1.5, _unlink_takes("float")),
    ("unlink", True, _unlink_takes("bool")),
    ("unlink", ["lazy"], _unlink_takes("list")),
    ("unlink", {"lazy": None}, _unlink_takes("dict")),
    ("unlink", {}, _unlink_takes("dict")),
    ("unlink", object(), _unlink_takes("object")),
    ("weighting", 5, _weighting_takes("int")),
    ("weighting", 1.5, _weighting_takes("float")),
    ("weighting", False, _weighting_takes("bool")),
    ("weighting", ["bm25"], _weighting_takes("list")),
    ("weighting", b"bm25", _weighting_takes("bytes")),
    ("weighting", object(), _weighting_takes("object")),
], ids=lambda value: value if isinstance(value, str) and " " not in value else "")
def test_an_unlink_or_a_weighting_of_another_type_is_refused_by_name(field, value, words):
    """`unlink` takes a str, and `weighting` a str or a dict. A value of any
    other type is refused with ValueError naming the field, what it takes and
    the type given, and None is the default as it is for every field."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={field: value})
    assert str(refusal.value) == words
    assert VectorDatabase().create("hnsw", dim=8, sparse={field: None}).dim == 8


def test_a_weighting_parameter_with_a_float_value_is_read_by_that_value(tmp_path):
    """A Decimal and a Fraction given as weighting parameters are read by
    their float values."""
    index = VectorDatabase().create("hnsw", dim=8, sparse={
        "weighting": {"type": "bm25", "k1": Decimal("1.5"), "b": Fraction(1, 2)}})
    path = tmp_path / "decimal.zdb"
    index.save(str(path))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert config["spaces"][0]["index"]["weighting"] == {"type": "bm25", "k1": 1.5, "b": 0.5}


def _unread(key, rule, reads):
    return (f"sparse['weighting'] holds the key '{key}', which weighting '{rule}' does not "
            f"read. Weighting '{rule}' reads {reads}.")


BM25_READS = "type, b and k1"


@pytest.mark.parametrize("weighting, words", [
    ({"type": "bm25", "K1": 1.5}, _unread("K1", "bm25", BM25_READS)),
    ({"type": "dot", "k1": 1.5}, _unread("k1", "dot", "type alone")),
    ({"type": "bm25", "K1": None}, _unread("K1", "bm25", BM25_READS)),
    ({"type": "bm25", "k1": 1.5, "x": 2 ** 70}, _unread("x", "bm25", BM25_READS)),
    ({"type": "bm25", "x": HUGE}, _unread("x", "bm25", BM25_READS)),
    ({"x": float("inf"), "type": "dot"}, _unread("x", "dot", "type alone")),
    ({"type": "bm25", "x": [2 ** 70], "y": 1}, _unread("x", "bm25", BM25_READS)),
], ids=["misspelled-k1", "dot-k1", "misspelled-k1-none", "integer-past-the-range",
        "integer-python-cannot-write", "before-its-value-is-read", "first-unread-key"])
def test_a_sparse_declaration_refuses_a_weighting_key_its_weighting_does_not_read(weighting,
                                                                                  words):
    """A key of a weighting given as a mapping that the weighting its type
    names does not read is refused by name with ValueError, naming the keys
    that weighting reads, before any other value of the mapping is read. The
    keys a weighting reads are those it writes back."""
    unraisable = []
    hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        with pytest.raises(ValueError) as refusal:
            VectorDatabase().create("hnsw", dim=8, sparse={"weighting": weighting})
    finally:
        sys.unraisablehook = hook
    assert str(refusal.value) == words
    assert unraisable == []


@pytest.mark.parametrize("weighting, words", [
    ({"type": "bm26", "K1": (1,)}, _type_takes("'bm26'")),
    ({"K1": 1.5}, "sparse['weighting'] is missing 'type', which must be 'dot' or 'bm25'"),
    ({}, "sparse['weighting'] is missing 'type', which must be 'dot' or 'bm25'"),
], ids=["unknown-type", "no-type", "empty"])
def test_a_weighting_with_an_unknown_type_or_none_is_refused_before_its_other_keys(weighting, words):
    """A weighting whose type is unknown or missing is refused for its type,
    and no other key of it is named."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={"weighting": weighting})
    assert str(refusal.value) == words


def test_a_weighting_takes_the_keys_it_writes_back(tmp_path):
    """type, k1 and b of bm25, and type alone of dot, are read and written
    back."""
    for weighting in [{"type": "bm25", "k1": 1.5, "b": 0.6}, {"type": "dot"}]:
        index = VectorDatabase().create("hnsw", dim=8, sparse={"weighting": weighting})
        path = tmp_path / f"{weighting['type']}.zdb"
        index.save(str(path))
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        assert config["spaces"][0]["index"]["weighting"] == weighting


# ------------------------------------------------------------
# A sparse space's name is one folder name every system holds
# ------------------------------------------------------------
def _not_one_folder(name, reason):
    return (f"The sparse space's name {name} {reason}, and a space's name is the folder its "
            f"files are saved in, so give one folder name every system holds: not '.' or '..', "
            f"with no '/', '\\', ':', '*', '?', '\"', '<', '>' or '|', no character below U+0020 "
            f"or lone surrogate, no dot or space at its end, at most 255 bytes in UTF-8, and not "
            f"a name Windows keeps for a device, such as 'nul' or 'con'.")


DEVICE = "is a name Windows keeps for a device"


@pytest.mark.parametrize("name, reason", [
    (".", "is '.'"), ("..", "is '..'"), ("a/b", "holds '/'"), ("../../escape", "holds '/'"),
    ("a\\b", "holds '\\'"), ("..\\..\\escape", "holds '\\'"), ("a:b", "holds ':'"),
    ("a*b", "holds '*'"), ("a?b", "holds '?'"), ('a"b', "holds '\"'"), ("a<b", "holds '<'"),
    ("a>b", "holds '>'"), ("a|b", "holds '|'"), ("a\x00b", "holds a character below U+0020"),
    ("a\x1fb", "holds a character below U+0020"), ("a.", "ends in a dot"),
    ("a ", "ends in a space"), ("x" * 256, "is 256 bytes long"),
    ("é" * 128, "is 256 bytes long"), ("nul", DEVICE), ("NUL", DEVICE), ("con", DEVICE),
    ("prn.txt", DEVICE), ("aux .gz", DEVICE), ("com0", DEVICE), ("COM9", DEVICE),
    ("lpt1", DEVICE), ("lpt³", DEVICE),
], ids=["dot", "dot-dot", "slash", "leads-outside", "backslash", "leads-outside-backslash",
        "colon", "star", "question", "quote", "less", "greater", "bar", "nul-character",
        "control-character", "ends-in-a-dot", "ends-in-a-space", "256-bytes",
        "256-bytes-of-two-byte-characters", "nul", "nul-upper", "con", "prn-extension",
        "aux-space-extension", "com0", "com9", "lpt1", "lpt-superscript"])
def test_a_sparse_space_name_that_is_not_one_folder_name_is_refused(name, reason):
    """create() refuses with ValueError, before anything is built, a sparse
    space name that is not one folder name every system holds, naming the
    first rule it breaks, since the space's files are saved in the folder
    its name names, and a name such as '../../x' would lead a save
    outside its directory."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={"name": name})
    assert str(refusal.value) == _not_one_folder(f"'{name}'", reason)


def test_a_sparse_space_name_holding_a_lone_surrogate_is_refused_under_the_same_rule():
    """A str holding a lone surrogate, which no folder's name holds, is
    refused under the rule of a space's name, named as Python writes it."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, sparse={"name": "x\ud800"})
    assert str(refusal.value) == _not_one_folder("'x\\ud800'", "holds a lone surrogate")


@pytest.mark.parametrize("name", ["terms", "térmes", "a.b", "a b", ".x", "nulx", "con_x",
                                  "com10", "-"])
def test_a_sparse_space_name_every_system_holds_saves_and_loads(tmp_path, name):
    """A name of one folder every system holds is taken: the space saves
    under spaces/<name>/, and the directory loads and answers a sparse
    query."""
    index = VectorDatabase().create("hnsw", dim=8, sparse={"name": name})
    index.add([{"id": f"r{i}", "vector": [float(i + j) for j in range(8)],
                "sparse": {"dims": [i % 3, 7], "values": [1.0, 2.0]}} for i in range(5)])
    path = tmp_path / "named.zdb"
    index.save(str(path))
    assert (path / "spaces" / name / "postings.zdbsparse").is_file()
    loaded = VectorDatabase().load(str(path))
    assert len(loaded) == 5
    assert len(loaded.query(arms=[{"sparse": {"dims": [7], "values": [1.0]}}], top_k=10)) == 5


def test_a_sparse_space_name_of_255_bytes_is_taken(tmp_path):
    """The longest name every system holds, 255 bytes in UTF-8, is taken,
    and a space under it saves and loads. It runs on Linux, macOS and
    Windows in CI, so it holds the bound on each, and the engine alone reads
    the long path."""
    for number, name in enumerate(["x" * 255, "é" * 127 + "x"]):
        index = VectorDatabase().create("hnsw", dim=8, sparse={"name": name})
        index.add({"id": "r0", "vector": [0.5] * 8, "sparse": {"dims": [1], "values": [1.0]}})
        path = tmp_path / f"long{number}.zdb"
        index.save(str(path))
        loaded = VectorDatabase().load(str(path))
        assert len(loaded) == 1
        assert len(loaded.query(arms=[{"sparse": {"dims": [1], "values": [1.0]}}], top_k=1)) == 1


# ------------------------------------------------------------
# A quantization count that is not an int names its type
# ------------------------------------------------------------
@pytest.mark.parametrize("scheme", ["pq", "int8"])
@pytest.mark.parametrize("key, value", [("training_size", "2000"), ("training_size", 2000.0),
                                        ("max_training_vectors", "5000")],
                         ids=["training_size-str", "training_size-float",
                              "max_training_vectors-str"])
def test_a_quantization_count_that_is_not_an_int_names_its_type(scheme, key, value):
    """A training_size or max_training_vectors that is not an int raises
    ValueError naming the value and its type, under both schemes."""
    config = {"type": scheme, key: value}
    if scheme == "pq":
        config["subvectors"] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as refusal:
            VectorDatabase().create("hnsw", dim=8, quantization_config=config)
    assert str(refusal.value) == (
        f"{key} must be an integer, got {value!r}, of type {type(value).__name__}.")


# ------------------------------------------------------------
# None for a quantization key is the key left out
# ------------------------------------------------------------
@pytest.mark.parametrize("config", [
    {"type": "pq", "subvectors": 2, "bits": None},
    {"type": "pq", "subvectors": 2, "storage_mode": None},
    {"type": "int8", "storage_mode": None},
], ids=["pq-bits", "pq-storage_mode", "int8-storage_mode"])
def test_none_for_a_quantization_key_with_a_default_is_that_default(config):
    """None for bits or storage_mode is the key left out, as it is for every
    other key of a quantization config, so the index takes the default."""
    without = {key: value for key, value in config.items() if value is not None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given = VectorDatabase().create("hnsw", dim=8, quantization_config=config)
        left_out = VectorDatabase().create("hnsw", dim=8, quantization_config=without)
    assert given.get_quantization_info() == left_out.get_quantization_info()


# ------------------------------------------------------------
# A quantization key the scheme does not read is refused
# ------------------------------------------------------------
@pytest.mark.parametrize("config, words", [
    ({"type": "pq", "subvector": 4},
     "quantization_config holds the key 'subvector', which type 'pq' does not read. Type 'pq' "
     "reads type, subvectors, bits, training_size, max_training_vectors and storage_mode."),
    ({"type": "int8", "trainingsize": 2000},
     "quantization_config holds the key 'trainingsize', which type 'int8' does not read. Type "
     "'int8' reads type, scale, training_size, max_training_vectors and storage_mode."),
], ids=["pq", "int8"])
def test_a_quantization_key_the_scheme_does_not_read_is_refused(config, words):
    """The engine reads the keys a scheme names alone, so a key the scheme
    does not read would change nothing, and create() raises ValueError
    naming it and the keys the scheme reads."""
    with pytest.raises(ValueError) as refusal:
        VectorDatabase().create("hnsw", dim=8, quantization_config=config)
    assert str(refusal.value) == words
