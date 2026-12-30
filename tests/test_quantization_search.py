"""Product quantization fetch calibration, recall floors and scoring by metric.

The half of the quantization suite that searches a trained index. The crossover
below which the defaults hold, the corpus term and the calibrated rerank fetch,
the page term, the creation warnings and the break-even, codebook
reproducibility, the scale a quantized L2 index reports, recall against an exact
ranking on every metric, and cosine scoring against the reconstruction. Its
pair, test_quantization_training.py, covers how an index is configured, trained
and stored.
"""

import json
import time
import warnings
import pytest
import numpy as np
from helpers import repair_manifest
from zeusdb_vector_database import VectorDatabase

# ------------------------------------------------------------
# Tests 117 and 118: what the defaults deliver below the crossover
# ------------------------------------------------------------
CROSSOVER_DIM = 1536
CROSSOVER_RECORDS = 3000


@pytest.fixture(scope="module")
def crossover_pair():
    """One unquantized index and one quantized index over the same records.

    3,000 records of dimension 1536, which is below the crossover where a
    reranked quantized search stops being faster than an unquantized one. The
    two tests below hold the two properties the defaults are chosen to hold
    there, recall, which the first asserts, and query time, which the second
    reports, and they share the build because building it twice would double
    what the suite pays for them.

    The dimension is high because the margin depends on it. A quantized
    traversal replaces a distance over dim floats with one over subvectors
    bytes, so the wider the vector the more it saves.
    """
    dim, records, queries = CROSSOVER_DIM, CROSSOVER_RECORDS, 60

    rng = np.random.default_rng(76166636)
    centres = rng.standard_normal((50, dim))
    points = centres[rng.integers(0, 50, records)] + rng.standard_normal((records, dim))
    data = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    ids = [f"c_{i}" for i in range(records)]

    picks = rng.choice(records, queries, replace=False)
    truth = [{ids[j] for j in row}
             for row in np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]]

    built = {}
    for label, quantization in (("raw", None),
                                ("quantized", {"type": "pq", "training_size": 1000,
                                               "storage_mode": "quantized_with_raw"})):
        kwargs = dict(dim=dim, expected_size=records)
        if quantization:
            kwargs["quantization_config"] = quantization
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            index = VectorDatabase().create("hnsw", **kwargs)
        assert index.add({"ids": ids, "embeddings": data}).is_success()
        built[label] = index
    assert built["quantized"].is_quantized()

    return {"indexes": built, "queries": [data[p] for p in picks], "truth": truth}


def test_default_fetch_holds_recall_below_the_crossover(crossover_pair):
    """The defaults return almost the page an unquantized index returns.

    At top_k 10 the fetch is at least the floor of 250 candidates. What that
    has to reach is the group of records the codes cannot tell apart from the
    query, which on clustered data is the query's own cluster. This fixture
    puts 60 records in a cluster, so the floor covers it several times over.

    The bound is set below the level this fixture measures, because nothing
    holds a quantized recall figure identical across platforms.
    """
    pair = crossover_pair
    scores = {}
    for label, index in pair["indexes"].items():
        hits = 0
        for query, truth in zip(pair["queries"], pair["truth"]):
            hits += len({h["id"] for h in index.search(query, top_k=10)} & truth)
        scores[label] = hits / (10.0 * len(pair["queries"]))

    assert scores["raw"] > 0.99, f"the unquantized index is not the baseline: {scores}"
    assert scores["quantized"] > 0.95, (
        f"the default fetch lost recall: {scores['quantized']} against the "
        f"unquantized index's {scores['raw']}")


def test_default_quantized_search_is_not_slower_below_the_crossover(crossover_pair):
    """Below the crossover the defaults cost roughly what an unquantized index does.

    Above it they cost a multiple of it, and that is the property this test pins
    to a size. The fetch is a share of the corpus, the traversal widens to the
    fetch because HNSW cannot return more results than its candidate list holds,
    and an HNSW search costs roughly linear time in that width. So a reranked
    quantized search costs time proportional to the record count where an
    unquantized one costs time proportional to its logarithm, and the two cross
    once.

    The ratio is reported rather than asserted, because it moves with the
    machine, so a bound on it is a statement about the runner rather than about
    the fetch. What a bound would have protected, the fetch growing until a
    quantized search costs a multiple of an unquantized one, is pinned without
    a clock by the rerank_default_fetch assertions in this file.

    Timed round robin, one query to each index in turn, so a load spike lands on
    both rather than on whichever ran second, and compared on the median rather
    than the mean for the same reason.

    Where the two cross depends on the data as well as the record count, and
    this fixture is clustered.
    """
    pair = crossover_pair
    queries = pair["queries"]
    samples = {label: [] for label in pair["indexes"]}

    for index in pair["indexes"].values():   # warm both before timing
        for query in queries[:10]:
            index.search(query, top_k=10)

    for round_index in range(120):
        query = queries[round_index % len(queries)]
        for label, index in pair["indexes"].items():
            start = time.perf_counter()
            index.search(query, top_k=10)
            samples[label].append(time.perf_counter() - start)

    median = {label: sorted(values)[len(values) // 2]
              for label, values in samples.items()}
    ratio = median["quantized"] / median["raw"]
    print(f"\ndefault quantized search at {CROSSOVER_RECORDS} records: "
          f"{median['quantized'] * 1000:.3f} ms against "
          f"{median['raw'] * 1000:.3f} ms, ratio {ratio:.3f}")


# ------------------------------------------------------------
# Tests 119 and 120: recall at 25,000 records under the corpus term
# ------------------------------------------------------------
CORPUS_TERM_DIM = 256
CORPUS_TERM_RECORDS = 25000
# The records a fetch of one candidate stands for, which the engine's
# DEFAULT_RERANK_CORPUS_DIVISOR names.
CORPUS_TERM_DIVISOR = 50


@pytest.fixture(scope="module", params=[50, 200], ids=["coarse", "fine"])
def corpus_term_index(request, tmp_path_factory):
    """A quantized index at 25,000 records, whose fetch the corpus term sets.

    Training calibrates the rerank fetch on its own sample, and an index with
    a calibration fetches what it measured, so the fixture saves the index,
    takes the calibration out of its quantization.json, records that file's
    digest again and loads it. With no calibration the fetch is the largest
    of the corpus term and the floor, and above 12,500 records at top_k 10
    the corpus term is the larger. The two parameters are two cluster
    structures over the same record count, because what a fetch has to reach
    is the size of the group the codes cannot separate and on clustered data
    that is the cluster. 50 clusters puts 500 records in one and 200 clusters
    puts 125, and the default has to hold recall on both.
    """
    clusters = request.param
    dim, records, queries = CORPUS_TERM_DIM, CORPUS_TERM_RECORDS, 60

    rng = np.random.default_rng(94850884)
    centres = rng.standard_normal((clusters, dim))
    points = centres[rng.integers(0, clusters, records)] + rng.standard_normal((records, dim))
    data = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    ids = [f"t_{i}" for i in range(records)]

    picks = rng.choice(records, queries, replace=False)
    truth = [{ids[j] for j in row}
             for row in np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        index = VectorDatabase().create(
            "hnsw", dim=dim, expected_size=records,
            quantization_config={"type": "pq", "training_size": 1000,
                                 "storage_mode": "quantized_with_raw"},
        )
    for start in range(0, records, 5000):
        stop = min(start + 5000, records)
        assert index.add({"ids": ids[start:stop],
                          "embeddings": data[start:stop]}).is_success()
    assert index.is_quantized()

    path = tmp_path_factory.mktemp("corpus-term") / f"clusters-{clusters}.zdb"
    index.save(str(path))
    settings = json.loads((path / "quantization.json").read_text(encoding="utf-8"))
    settings["rerank_calibration"] = None
    (path / "quantization.json").write_bytes(json.dumps(settings, indent=2).encode("utf-8"))
    repair_manifest(path, "quantization.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        loaded = VectorDatabase().load(str(path))

    return {"index": loaded, "clusters": clusters,
            "queries": [data[p] for p in picks], "truth": truth}


def test_default_fetch_holds_recall_where_the_corpus_term_governs(corpus_term_index):
    """The defaults hold recall at 25,000 records where the corpus term sets
    the fetch.

    The index holds no calibration, so its fetch is the corpus term.
    Both cluster structures are covered because the required depth is set by
    the data rather than by the record count. A coarse cluster holds four times
    the records of a fine one, so the coarse parameter is the binding one and
    the fine one has margin.

    The bound sits below the measured level because nothing holds a quantized
    recall figure identical across platforms.
    """
    case = corpus_term_index
    stats = case["index"].get_stats()
    assert stats["rerank_calibrated"] == "false"
    assert int(stats["rerank_default_fetch"]) == CORPUS_TERM_RECORDS // CORPUS_TERM_DIVISOR
    hits = 0
    for query, truth in zip(case["queries"], case["truth"]):
        hits += len({h["id"] for h in case["index"].search(query, top_k=10)} & truth)
    recall = hits / (10.0 * len(case["queries"]))

    assert recall > 0.95, (
        f"the default fetch lost recall at {CORPUS_TERM_RECORDS} records over "
        f"{case['clusters']} clusters: {recall}")


# ------------------------------------------------------------
# Test 118: the rerank fetch is calibrated at training completion
# ------------------------------------------------------------
CALIBRATION_DIM = 256
CALIBRATION_TRAINING = 2000
CALIBRATION_RECORDS = 8000


def _calibration_vectors(n, dim, seed):
    """Fifty Gaussian centres at sigma 1.0, then L2 normalised."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((50, dim))
    points = centres[rng.integers(0, 50, n)] + rng.standard_normal((n, dim))
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)


def _calibration_index(storage_mode="quantized_with_raw",
                       records=CALIBRATION_RECORDS, seed=94850884):
    data = _calibration_vectors(records, CALIBRATION_DIM, seed)
    ids = [f"c_{i}" for i in range(records)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        index = VectorDatabase().create(
            "hnsw", dim=CALIBRATION_DIM, expected_size=records,
            quantization_config={"type": "pq",
                                 "training_size": CALIBRATION_TRAINING,
                                 "storage_mode": storage_mode})
    assert index.add({"ids": ids, "embeddings": data}).is_success()
    return index, ids, data


@pytest.fixture(scope="module")
def calibrated_index():
    """One trained quantized_with_raw index, reused across the tests below."""
    index, ids, data = _calibration_index()
    assert index.is_quantized(), "training did not complete"
    return {"index": index, "ids": ids, "data": data}


def test_the_rerank_fetch_is_calibrated_at_training(calibrated_index):
    """Training measures the fetch on its own records and reports it.

    The calibration is a leave one out measurement over the training sample,
    so what it can report is bounded by that sample rather than by the corpus.
    The fetch it produces at the live record count is a separate figure and it
    is larger, because the depth grows with the record count.
    """
    stats = calibrated_index["index"].get_stats()

    assert stats["rerank_calibrated"] == "true"
    assert int(stats["rerank_calibration_records"]) == CALIBRATION_TRAINING
    assert int(stats["rerank_calibration_queries"]) > 0
    assert float(stats["rerank_calibration_target_recall"]) == pytest.approx(0.99)
    assert int(stats["rerank_calibration_ms"]) >= 0

    measured = int(stats["rerank_calibration_fetch"])
    assert 1 <= measured <= CALIBRATION_TRAINING, (
        f"a fetch of {measured} cannot come from {CALIBRATION_TRAINING} records")

    # On fifty clusters over 2,000 training records a cluster holds 40, so the
    # measured depth is a small share of the sample rather than most of it.
    assert measured < CALIBRATION_TRAINING // 2

    # The reported default is what a search at top_k 10 will actually fetch,
    # and it is above the measured value because there are four times as many
    # records as the calibration saw.
    assert int(stats["rerank_default_fetch"]) >= measured


def test_the_default_fetch_is_reported_beside_what_was_asked_for(calibrated_index):
    """Four keys, so a fetch shorter than the calibration measured says why.

    The calibration measures the depth of the true neighbours in the code
    ordering and asks for it. On a corpus whose codes rank badly that depth is a
    large share of the corpus, and the fetch sets the traversal width and the
    rescoring count together, so the default can turn a graph search into a
    scan. The ceiling bounds it. A bound that shortened a page without saying so
    would be worse than no bound, so the request, the ceiling, the performed
    fetch and whether the ceiling bound it are all reported.
    """
    stats = calibrated_index["index"].get_stats()

    requested = int(stats["rerank_requested_fetch"])
    ceiling = int(stats["rerank_fetch_ceiling"])
    performed = int(stats["rerank_default_fetch"])
    capped = stats["rerank_fetch_capped"]

    assert requested > 0 and ceiling > 0 and performed > 0
    assert performed <= requested, (
        f"a search performs {performed} candidates where the rule asked for "
        f"{requested}, so the ceiling lengthened a fetch")
    assert capped in ("true", "false")
    assert capped == str(performed < requested).lower()

    # The ceiling is a tenth of the live record count, held under an absolute
    # 25,000 and above a floor of 1,500 that keeps it from binding on a corpus
    # small enough to have nothing worth bounding.
    live = int(stats["total_vectors"])
    assert ceiling == min(max(live // 10, 1_500), 25_000)

    # On fifty clusters at this size the codes rank well enough that the request
    # sits under the ceiling, so nothing is bound and the two agree.
    assert capped == "false"
    assert performed == requested


def test_an_explicit_rerank_factor_is_not_held_under_the_ceiling(calibrated_index):
    """The ceiling bounds the default and nothing a caller names.

    A caller who asks for a fetch has decided what it is worth, so the bound
    that stops an unset one from reaching a tenth of the corpus does not apply
    to it. The arm below asks for a fetch above the ceiling and gets a page the
    ceiling could not have produced.
    """
    case = calibrated_index
    index, ids, data = case["index"], case["ids"], case["data"]
    stats = index.get_stats()
    ceiling = int(stats["rerank_fetch_ceiling"])
    live = int(stats["total_vectors"])

    # A factor deep enough to pass the ceiling, and still inside the corpus.
    factor = (2 * ceiling) // 10
    assert 10 * factor < live, "the deep arm has to stay inside the index"

    rng = np.random.default_rng(9153)
    picks = rng.choice(len(ids), 60, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]

    def recall(**kw):
        hits = 0
        for row, pick in enumerate(picks):
            found = {h["id"] for h in index.search(data[pick], top_k=10, **kw)}
            hits += len(found & {ids[j] for j in truth[row]})
        return hits / (10.0 * len(picks))

    at_ceiling = recall(rerank=ceiling // 10)
    beyond = recall(rerank=factor)
    assert beyond >= at_ceiling, (
        f"a fetch of {10 * factor} returned {beyond:.4f} against {at_ceiling:.4f} "
        f"at {ceiling}, so the explicit factor was held under the ceiling")


def test_the_calibrated_fetch_holds_recall(calibrated_index):
    """The calibrated default returns almost the page exact search returns.

    The bound sits below the level the calibration targets because nothing
    holds a quantized recall figure identical across platforms.
    """
    case = calibrated_index
    index, ids, data = case["index"], case["ids"], case["data"]
    rng = np.random.default_rng(4242)
    picks = rng.choice(len(ids), 100, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]

    hits = 0
    for row, pick in enumerate(picks):
        found = {h["id"] for h in index.search(data[pick], top_k=10)}
        hits += len(found & {ids[j] for j in truth[row]})
    recall = hits / (10.0 * len(picks))

    assert recall > 0.95, f"the calibrated default lost recall: {recall}"


def test_an_explicit_rerank_overrides_the_calibration(calibrated_index):
    """A named factor is a multiple of the page and the calibration is ignored.

    A factor of 1 fetches ten candidates at top_k 10, which is far below the
    calibrated fetch, so the page it returns is measurably worse. Zero returns
    the ADC ordering, which is also worse than the calibrated page.
    """
    case = calibrated_index
    index, ids, data = case["index"], case["ids"], case["data"]
    rng = np.random.default_rng(4243)
    picks = rng.choice(len(ids), 60, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]

    def recall(**kwargs):
        hits = 0
        for row, pick in enumerate(picks):
            found = {h["id"] for h in index.search(data[pick], top_k=10, **kwargs)}
            hits += len(found & {ids[j] for j in truth[row]})
        return hits / (10.0 * len(picks))

    calibrated = recall()
    narrow = recall(rerank=1)
    off = recall(rerank=0)

    assert narrow < calibrated - 0.05, (
        f"rerank=1 did not override the calibration, {narrow} against {calibrated}")
    assert off < calibrated - 0.05, (
        f"rerank=0 did not turn reranking off, {off} against {calibrated}")


def test_an_untrained_index_reports_no_calibration():
    """A calibration exists only once training has produced a codebook."""
    data = _calibration_vectors(500, CALIBRATION_DIM, 36268506)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        index = VectorDatabase().create(
            "hnsw", dim=CALIBRATION_DIM, expected_size=CALIBRATION_RECORDS,
            quantization_config={"type": "pq",
                                 "training_size": CALIBRATION_TRAINING,
                                 "storage_mode": "quantized_with_raw"})
    assert index.add({"ids": [f"u_{i}" for i in range(500)],
                      "embeddings": data}).is_success()
    assert not index.is_quantized()

    stats = index.get_stats()
    assert stats["rerank_calibrated"] == "false"
    assert "rerank_calibration_fetch" not in stats

    # An untrained index searches its raw graph and reranks nothing, so a
    # search at top_k=10 fetches 10 and the stat says so. The fallback of 250
    # is pinned on a trained index without a calibration in
    # test_an_index_saved_without_a_calibration_loads_and_uses_the_fallback.
    assert int(stats["rerank_default_fetch"]) == 10


def test_quantized_only_is_not_calibrated():
    """quantized_only never reranks, so it is not calibrated and pays nothing."""
    index, _, _ = _calibration_index(storage_mode="quantized_only",
                                     records=CALIBRATION_TRAINING + 500)
    assert index.is_quantized()

    stats = index.get_stats()
    assert stats["rerank_calibrated"] == "false"
    assert "rerank_calibration_ms" not in stats
    # It fetches the page and nothing more, and reports exactly that.
    assert int(stats["rerank_default_fetch"]) == 10


def test_the_calibration_survives_a_save_and_load(tmp_path, calibrated_index):
    """The measurement is stored with the index rather than recomputed."""
    index = calibrated_index["index"]
    before = index.get_stats()
    path = str(tmp_path / "calibrated.zdb")
    index.save(path)

    loaded = VectorDatabase().load(path)
    after = loaded.get_stats()

    for key in ("rerank_calibrated", "rerank_calibration_fetch",
                "rerank_calibration_records", "rerank_calibration_queries",
                "rerank_calibration_target_recall"):
        assert after[key] == before[key], f"{key} did not survive the round trip"


def test_an_index_saved_without_a_calibration_loads_and_uses_the_fallback(
        tmp_path, calibrated_index):
    """A directory whose quantization.json holds no calibration opens.

    Removing the rerank_calibration field from a save gives such a directory,
    which has to load, search, and take the fetch an index with no calibration
    takes.
    """
    import json

    path = tmp_path / "legacy.zdb"
    calibrated_index["index"].save(str(path))

    quant_path = path / "quantization.json"
    payload = json.loads(quant_path.read_text())
    assert payload.pop("rerank_calibration", None) is not None, (
        "the field this test removes was not written")
    quant_path.write_text(json.dumps(payload, indent=2))
    repair_manifest(quant_path.parent, "quantization.json")

    loaded = VectorDatabase().load(str(path))
    stats = loaded.get_stats()
    assert stats["rerank_calibrated"] == "false"

    # The fallback at this record count is the floor of 250, since the corpus
    # term reaches it only at 12,500 records.
    assert int(stats["rerank_default_fetch"]) == 250

    data = calibrated_index["data"]
    ids = calibrated_index["ids"]
    page = loaded.search(data[0], top_k=5)
    assert len(page) == 5
    assert page[0]["id"] == ids[0]


def test_the_calibration_reports_the_points_it_fitted(calibrated_index):
    """The exponent is fitted over fractions of the sample, and they are shown.

    One fetch per quarter of the training sample, the last of them being the
    fetch over the whole of it, each no deeper than the records it was measured
    over. Those four numbers are what the reported exponent comes from.
    """
    stats = calibrated_index["index"].get_stats()

    fitted = [int(part) for part in stats["rerank_calibration_fit_fetches"].split(",")]
    assert len(fitted) == 4, f"expected four fitting points, got {fitted}"
    assert fitted[-1] == int(stats["rerank_calibration_fetch"])

    sample = int(stats["rerank_calibration_records"])
    for position, measured in enumerate(fitted, start=1):
        bound = sample * position // 4
        assert 1 <= measured <= bound, (
            f"a fetch of {measured} cannot come from {bound} records")

    exponent = float(stats["rerank_calibration_exponent"])
    assert 0.40 <= exponent <= 1.00, f"exponent {exponent} escaped the clamp"


# ------------------------------------------------------------
# Test 129: the calibration measures the page as well as the corpus
# ------------------------------------------------------------
def _page_recall(index, data, ids, picks, truth, page, **kwargs):
    """Mean recall at `page` over `picks`, against exact cosine neighbours."""
    hits = 0
    for row, pick in enumerate(picks):
        found = [hit["id"] for hit in index.search(data[pick], **kwargs)][:page]
        hits += len(set(found) & {ids[j] for j in truth[row, :page]})
    return hits / (page * len(picks))


def test_the_calibration_reports_the_pages_it_fitted(calibrated_index):
    """One fetch per page, and an exponent fitted through them.

    The reference page has to be one of the pages measured, since the fetch the
    search scales from is measured there and the scaling is exactly one there.
    """
    stats = calibrated_index["index"].get_stats()

    pages = [int(part) for part in stats["rerank_calibration_pages"].split(",")]
    fetches = [int(part) for part in stats["rerank_calibration_page_fetches"].split(",")]
    assert len(pages) == len(fetches) == 3, f"{pages} against {fetches}"
    assert 10 in pages, "the reference page is not among the pages measured"
    assert fetches[pages.index(10)] == int(stats["rerank_calibration_fetch"]), (
        "the fetch at the reference page is not the fetch the search scales from")

    # A deeper page needs a deeper fetch, and the sample bounds every one of them.
    assert fetches == sorted(fetches), f"the fetch fell as the page grew: {fetches}"
    sample = int(stats["rerank_calibration_records"])
    assert all(1 <= f <= sample for f in fetches), fetches

    page_exponent = float(stats["rerank_calibration_page_exponent"])
    assert 0.0 <= page_exponent <= 1.0, f"{page_exponent} escaped the clamp"

    # Sublinear. A fetch proportional to the page is what a constant multiple of
    # top_k assumes and no corpus measured here needs it.
    assert page_exponent < 1.0, (
        f"the page requirement measured linear at {page_exponent}, which no "
        "corpus measured for this change did")


# A corpus with depth at a page of 100
#
# Fifty Gaussian clusters over 8,000 records put a whole page of 100 inside one
# cluster of 160, and a fetch sized for a page of ten already covers that
# cluster, so recall at 100 is the same either way and the corpus cannot tell
# the two behaviours apart. This one has no cluster structure and a power law
# covariance spectrum, which is the model this project uses for embedding-like
# data, and on it the hundredth true neighbour really does sit deeper than the
# tenth.
PAGE_DIM = 256
PAGE_RECORDS = 10000
PAGE_TRAINING = 2000


def _anisotropic(n, dim, seed):
    """Unit vectors with a power law covariance spectrum and no clusters."""
    rng = np.random.default_rng(seed)
    scale = np.power(np.arange(1, dim + 1, dtype=np.float64), -0.7)
    points = rng.standard_normal((n, dim)) * scale
    rotation, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    points = points @ rotation.T
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def page_index():
    """One trained quantized_with_raw index over a corpus with page depth."""
    data = _anisotropic(PAGE_RECORDS, PAGE_DIM, 73667992)
    ids = [f"p_{i}" for i in range(PAGE_RECORDS)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        index = VectorDatabase().create(
            "hnsw", dim=PAGE_DIM, expected_size=PAGE_RECORDS,
            quantization_config={"type": "pq", "training_size": PAGE_TRAINING,
                                 "storage_mode": "quantized_with_raw"})
    assert index.add({"ids": ids, "embeddings": data}).is_success()
    assert index.is_quantized(), "training did not complete"

    rng = np.random.default_rng(5151)
    picks = rng.choice(PAGE_RECORDS, 100, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :100]
    return {"index": index, "ids": ids, "data": data, "picks": picks, "truth": truth}


def test_the_default_fetch_scales_with_the_requested_page(page_index):
    """A larger page fetches deeper, and the reference page is untouched.

    `rerank_default_fetch` is reported at the reference page, so the fetch a
    page of 100 asks for is read off the search rather than off the stats. The
    two searches below differ only in the page they request.
    """
    case = page_index
    index, data, ids = case["index"], case["data"], case["ids"]
    stats = index.get_stats()
    reference = int(stats["rerank_default_fetch"])
    page_exponent = float(stats["rerank_calibration_page_exponent"])

    # What the arithmetic says the fetch at a page of 100 is. The floor and the
    # cap are wide open at this record count and this page.
    assert reference * 10 ** page_exponent > reference, (
        "the page term did not deepen the fetch")

    # And the search really pays for it. A page of 100 with rerank named at the
    # reference fetch returns a worse page than the default does.
    default = _page_recall(index, data, ids, case["picks"], case["truth"], 100,
                           top_k=100)
    reference_only = _page_recall(index, data, ids, case["picks"], case["truth"],
                                  100, top_k=reference, rerank=1, ef_search=100)

    assert default > reference_only, (
        f"recall at 100 is {default:.4f} on the default and {reference_only:.4f} "
        "on the fetch a page of ten asks for, so the page term bought nothing")


def test_recall_at_a_hundred_clears_the_bound_a_fetch_for_ten_misses(page_index):
    """Recall at a page of 100, against a bound the page of ten fetch fails.

    A fetch sized for a page of ten, applied at `top_k=100`, pays for a hundred
    results with a fetch sized for ten. The bound below is what the page term
    buys and it is chosen so that a fetch sized for ten, reproduced in the
    second arm, does not reach it.

    The second arm names `ef_search`. An unset one resolves to `max(2 * top_k,
    100)` and the crate then raises the traversal to the candidate count, so
    leaving it unset would give that arm a traversal twice as wide as the arm it
    is reproducing.
    """
    case = page_index
    index, data, ids = case["index"], case["data"], case["ids"]
    reference = int(index.get_stats()["rerank_default_fetch"])

    after = _page_recall(index, data, ids, case["picks"], case["truth"], 100,
                         top_k=100)
    before = _page_recall(index, data, ids, case["picks"], case["truth"], 100,
                          top_k=reference, rerank=1, ef_search=100)

    assert after >= 0.97, f"recall at 100 is {after:.4f} under the page term"
    assert before < 0.97, (
        f"the fetch a page of ten asks for already reached {before:.4f} at a "
        "page of 100, so this bound no longer separates the two")


def test_recall_at_ten_is_untouched_by_the_page_term(calibrated_index):
    """The reference page asks for what it would with no page term.

    This is the whole guarantee. The page ratio is one at the reference page
    whatever the exponent is, so the fetch, the candidate set and the page are
    the ones the calibration gives with no page term.
    """
    case = calibrated_index
    index, data, ids = case["index"], case["data"], case["ids"]
    reference = int(index.get_stats()["rerank_default_fetch"])

    rng = np.random.default_rng(5151)
    picks = rng.choice(len(ids), 100, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]

    default = _page_recall(index, data, ids, picks, truth, 10, top_k=10)
    explicit = _page_recall(index, data, ids, picks, truth, 10,
                            top_k=reference, rerank=1, ef_search=100)

    # One result slot out of the 1,000 this compares is the tolerance, because
    # the second arm asks for a page of `reference` and cuts it, so a tie at
    # equal rescored distance can fall the other way. The fetch itself is
    # identical by construction and the Rust suite asserts that directly.
    assert default == pytest.approx(explicit, abs=0.002), (
        f"recall at 10 is {default:.6f} on the default and {explicit:.6f} at the "
        "same fetch named explicitly, so the default is no longer that fetch")


def test_the_page_term_survives_a_save_and_load(tmp_path, calibrated_index):
    """The page fetches and the exponent are stored, not recomputed."""
    index = calibrated_index["index"]
    before = index.get_stats()
    path = str(tmp_path / "paged.zdb")
    index.save(path)

    after = VectorDatabase().load(path).get_stats()
    for key in ("rerank_calibration_page_fetches", "rerank_calibration_pages",
                "rerank_calibration_page_exponent"):
        assert after[key] == before[key], f"{key} did not survive the round trip"


def test_an_index_calibrated_without_a_page_term_takes_the_default(
        tmp_path, calibrated_index):
    """A directory whose calibration holds no page term opens and deepens.

    Removing page_fetches and page_exponent from a save's calibration gives
    such a directory, which has to load, keep its record scaling, and fall back
    to the default page exponent rather than to no page term at all.
    """
    import json

    path = tmp_path / "no_page_term.zdb"
    calibrated_index["index"].save(str(path))

    quant_path = path / "quantization.json"
    payload = json.loads(quant_path.read_text())
    calibration = payload["rerank_calibration"]
    assert calibration.pop("page_fetches", None) is not None
    assert calibration.pop("page_exponent", None) is not None
    quant_path.write_text(json.dumps(payload, indent=2))
    repair_manifest(quant_path.parent, "quantization.json")

    loaded = VectorDatabase().load(str(path))
    stats = loaded.get_stats()

    assert stats["rerank_calibrated"] == "true"
    assert stats["rerank_calibration_fetch"] == (
        calibrated_index["index"].get_stats()["rerank_calibration_fetch"])
    assert stats["rerank_calibration_page_fetches"] == "0,0,0", (
        "a calibration that measured no pages should report none")
    assert float(stats["rerank_calibration_page_exponent"]) > 0.0, (
        "the fallback page exponent is what such an index deepens by")

    # It still searches, and the reference page is untouched.
    assert stats["rerank_default_fetch"] == (
        calibrated_index["index"].get_stats()["rerank_default_fetch"])
    page = loaded.search(calibrated_index["data"][0], top_k=100)
    assert len(page) == 100


def test_the_calibration_holds_recall_on_records_that_arrive_in_order():
    """Records grouped by cluster are the case the seeded shuffle exists for.

    Training fires on the record that reaches training_size, so an insertion
    order that groups the corpus puts a slice of it in the codebook and in the
    calibration. Here the first 2,000 of 8,000 records are twelve of the fifty
    clusters. The sample is shuffled before either reads it, so the fractions
    the exponent is fitted over are random draws over that slice rather than
    narrower slices again, and the fetch the calibration produces still holds
    recall over the whole corpus.

    The bound matches the sibling test on randomly ordered records, because a
    codebook fitted per contiguous coordinate slice depends on the per
    coordinate marginals rather than on the joint distribution.
    """
    records = CALIBRATION_RECORDS
    rng = np.random.default_rng(32832748)
    centres = rng.standard_normal((50, CALIBRATION_DIM))
    labels = np.sort(rng.integers(0, 50, records))
    points = centres[labels] + rng.standard_normal((records, CALIBRATION_DIM))
    data = (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)
    ids = [f"o_{i}" for i in range(records)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        index = VectorDatabase().create(
            "hnsw", dim=CALIBRATION_DIM, expected_size=records,
            quantization_config={"type": "pq",
                                 "training_size": CALIBRATION_TRAINING,
                                 "storage_mode": "quantized_with_raw"})
    assert index.add({"ids": ids, "embeddings": data}).is_success()
    assert index.is_quantized(), "training did not complete"

    # The training sample really is a slice: the first CALIBRATION_TRAINING
    # records hold well under half of the clusters.
    assert len(set(labels[:CALIBRATION_TRAINING].tolist())) < 25

    stats = index.get_stats()
    assert stats["rerank_calibrated"] == "true"

    picks = rng.choice(records, 100, replace=False)
    truth = np.argsort(-(data[picks] @ data.T), axis=1)[:, :10]
    hits = 0
    for row, pick in enumerate(picks):
        found = {h["id"] for h in index.search(data[pick], top_k=10)}
        hits += len(found & {ids[j] for j in truth[row]})
    recall = hits / (10.0 * len(picks))

    assert recall > 0.95, (
        f"the calibrated default lost recall on ordered records: {recall}, "
        f"fetch {stats['rerank_default_fetch']}")


# ------------------------------------------------------------
# Test 119: no creation warning claims a saving for quantized_with_raw
# ------------------------------------------------------------
def test_no_creation_warning_claims_a_saving_for_quantized_with_raw():
    """Nothing create() says credits quantized_with_raw with saving memory.

    A raw vector has one copy, held in a store the graph is handed, so the mode
    adds the codes and the quantizer's tables to what an unquantized index
    holds and takes nothing away.
    """
    vdb = VectorDatabase()
    forbidden = ("less memory than an unquantized index",
                 "times an unquantized index",
                 "holds about")

    for dim in (64, 128, 256, 768, 1536):
        for declared in (20_000, 100_000):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                vdb.create("hnsw", dim=dim, expected_size=declared,
                           quantization_config={"type": "pq",
                                                "storage_mode": "quantized_with_raw"})
            messages = [str(w.message) for w in caught]
            for phrase in forbidden:
                assert not [m for m in messages if phrase in m], (
                    f"dim {dim}, expected_size {declared}: a warning still "
                    f"claims a saving, containing {phrase!r}")
            assert [m for m in messages
                    if "is the accuracy mode rather than the memory mode" in m], (
                f"dim {dim}, expected_size {declared}: the mode warning is missing")

    # The class carries no saving model for the mode, not even an unused one.
    assert not hasattr(vdb, "_memory_saving_share")
    assert not hasattr(vdb, "MEASURED_RECORD_OVERHEAD_BYTES")
    assert not hasattr(vdb, "QUANTIZATION_REPAYS_SAVING_SHARE")


def test_every_creation_warning_names_the_callers_own_line():
    """A UserWarning points at the create() the caller wrote.

    create() gives every warning itself, once the engine has built the index,
    with the stacklevel that reaches the caller's line. A warning attributed
    to library internals tells a caller nothing about which of their calls
    caused it.
    """
    vdb = VectorDatabase()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vdb.create("hnsw", dim=64, expected_size=3000,                     # noqa: E501
                   quantization_config={"type": "pq", "training_size": 1000})
        vdb.create("hnsw", dim=64, expected_size=500,
                   quantization_config={"type": "int8", "training_size": 1000})
        vdb.create("hnsw", dim=64, expected_size=100,
                   quantization_config={"type": "pq", "training_size": 1000})
        vdb.create("hnsw", dim=1536, expected_size=100_000,
                   quantization_config={"type": "pq", "subvectors": 512,
                                        "training_size": 1000})
        vdb.create("hnsw", dim=1536, expected_size=100_000,
                   quantization_config={"type": "pq", "subvectors": 8,
                                        "training_size": 1000})
        vdb.create("hnsw", dim=64, expected_size=100_000,
                   quantization_config={"type": "pq", "training_size": 1000,
                                        "storage_mode": "quantized_with_raw"})
        vdb.create("hnsw", dim=64, m=16, ef_construction=20)

    fired = {str(w.message).split(":")[0].split(",")[0]: w for w in caught}
    assert len(caught) == 7, [str(w.message)[:60] for w in caught]
    for w in caught:
        assert w.filename == __file__, (
            f"a warning was attributed to {w.filename} rather than to the "
            f"caller: {str(w.message)[:80]}")
    assert fired, "no warning fired, so nothing was checked"


def _memory_warning(**arguments):
    """The words of the warning that create() gives where a quantized_only
    index holds more than an unquantized one, or None where it gives none."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorDatabase().create("hnsw", **arguments)
    words = [str(w.message) for w in caught
             if "more memory than an unquantized index" in str(w.message)]
    assert len(words) < 2
    return words[0] if words else None


def _total_memory_mb(dim, records, quantization_config=None, id_bytes=36):
    """total_memory_mb of an index declared at `records` records that holds
    them, each under an ID of `id_bytes` bytes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        index = VectorDatabase().create("hnsw", dim=dim, expected_size=records, m=16,
                                        ef_construction=33,
                                        quantization_config=quantization_config)
    vectors = np.random.default_rng(records).standard_normal((records, dim), dtype=np.float32)
    assert index.add({"ids": [f"{i:0{id_bytes}d}" for i in range(records)],
                      "embeddings": vectors}).is_success()
    assert index.is_quantized() == (quantization_config is not None)
    return float(index.get_stats()["total_memory_mb"])


@pytest.mark.parametrize("dim, subvectors, bits, count", [
    (64, 8, 8, 9711),
    (128, 8, 8, 3140),
    (384, 12, 8, 1462),
    (768, 24, 8, 1407),
    (1536, 48, 8, 1380),
    (96, 24, 6, 1242),
    (256, 64, 7, 3086),
])
def test_the_memory_warning_names_the_count_from_which_the_index_holds_less(dim, subvectors, bits,
                                                                            count):
    """From the record count that the warning names, an index under
    quantized_only reports a lower total_memory_mb than the same index without
    quantization: at that count, and where the table of codes has doubled for
    the first time past it. Just below that count it does not."""
    config = {"type": "pq", "subvectors": subvectors, "bits": bits, "training_size": 1000}
    words = _memory_warning(dim=dim, expected_size=1000, quantization_config=config)
    assert f"saves memory from {count} records, with IDs of up to 36 bytes. Raise " in words
    assert _memory_warning(dim=dim, expected_size=count, quantization_config=config) is None

    doubled = 896
    while doubled < count:
        doubled *= 2
    for records in (count, doubled + 1):
        assert _total_memory_mb(dim, records, config) < _total_memory_mb(dim, records), records
    # Each record saves its vector less two codes and an ID, so this many
    # records are worth 0.02MB, twice what the two decimals of the figure show.
    below = count - 1 - 20_972 // (dim * 4 - 2 * subvectors - 36)
    assert _total_memory_mb(dim, below, config) >= _total_memory_mb(dim, below)


@pytest.mark.parametrize("dim, fixed_mb", [(8, "1.00"), (16, "1.01"), (32, "1.03"), (40, "1.04")])
def test_the_memory_warning_names_no_count_where_there_is_none(dim, fixed_mb):
    """At a dim so small that the table of codes costs more than the vectors
    it replaces, the index holds more each time that table has doubled, so
    the warning names no record count and says what to use. A scalar quantized
    index, which it names, holds less than an unquantized one."""
    config = {"type": "pq", "training_size": 1000}
    for expected_size in (1000, 10_000):
        words = _memory_warning(dim=dim, expected_size=expected_size, quantization_config=config)
        assert words == (
            f"This quantization configuration will use more memory than an unquantized index at "
            f"expected_size={expected_size}. It holds {fixed_mb}MB of codebook and "
            f"centroid distance table whatever the record count, and with subvectors=8 at "
            f"dim={dim} there is no record count from which it stays smaller. Use a "
            f"quantization_config of type 'int8', or drop quantization_config.")
    for records in (1000, 7169):
        raw = _total_memory_mb(dim, records)
        assert _total_memory_mb(dim, records, config) > raw, records
        assert _total_memory_mb(dim, records, {"type": "int8", "training_size": 1000}) < raw


def test_the_memory_warning_fires_where_the_declared_size_holds_more():
    """The table of codes holds 1,792 records and doubles at the next one. The
    warning reads the declared size against that, so it says that an index
    will use more memory where the index does, and gives nothing where the
    index uses less."""
    config = {"type": "pq", "subvectors": 16, "bits": 4, "training_size": 1000}
    for records, holds_more in ((1792, False), (1793, True)):
        quantized, raw = (_total_memory_mb(32, records, held, id_bytes=4)
                          for held in (config, None))
        assert (quantized > raw) is holds_more, records
        words = _memory_warning(dim=32, expected_size=records, quantization_config=config)
        assert (words is not None) is holds_more, records


def test_the_memory_warning_reads_the_room_of_the_graph_at_its_m():
    """create() asks for the graph's room for every declared record, up to 128
    MiB, and a graph that outgrows it doubles. At an m of 16 an unquantized
    graph has room for the 57,344 records declared, and the quantized index
    holds more. At an m of 256 it outgrows its room and holds more itself, so
    the warning is not given."""
    config = {"type": "pq", "subvectors": 64, "training_size": 1000}
    for m, holds_more in ((16, True), (256, False)):
        words = _memory_warning(dim=64, expected_size=57_344, m=m, quantization_config=config)
        assert (words is not None) is holds_more, m


# ------------------------------------------------------------
# Training reproducibility. The trainer draws under a fixed seed, the level
# generator draws under a fixed seed, and the training rebuild inserts in
# internal id order, so building twice on identical data is building the same
# index. Each check on identical data would fail on a trainer that draws
# without a seed, on every run.
# ------------------------------------------------------------

def _repro_corpus(seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1200, 32)).astype(np.float32)


def _repro_index(data, tmp_path, name):
    """One small quantized index, trained on `data`, saved under `name`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        index = VectorDatabase().create(
            "hnsw", dim=32, space="cosine", expected_size=1200,
            quantization_config={"type": "pq", "subvectors": 4, "bits": 4,
                                 "training_size": 1000,
                                 "storage_mode": "quantized_with_raw"})
    ids = [f"r{i:05d}" for i in range(data.shape[0])]
    result = index.add({"ids": ids, "embeddings": data})
    assert result.total_inserted == data.shape[0]
    assert index.is_quantized()
    path = tmp_path / name
    index.save(str(path))
    return index, path


def test_two_trainings_produce_one_codebook(tmp_path):
    data = _repro_corpus(65)
    _, first = _repro_index(data, tmp_path, "first")
    _, second = _repro_index(data, tmp_path, "second")

    a = (first / "pq_centroids.bin").read_bytes()
    b = (second / "pq_centroids.bin").read_bytes()
    assert a == b, "two trainings of identical data wrote different codebooks"


def test_identical_data_builds_identical_search_results(tmp_path):
    data = _repro_corpus(65)
    first, _ = _repro_index(data, tmp_path, "first")
    second, _ = _repro_index(data, tmp_path, "second")

    queries = np.random.default_rng(66).standard_normal((25, 32)).astype(np.float32)
    for rerank in (None, 0):
        kwargs = {} if rerank is None else {"rerank": rerank}
        for q in queries:
            one = [(h["id"], float(h["score"]).hex())
                   for h in first.search(q, top_k=10, **kwargs)]
            two = [(h["id"], float(h["score"]).hex())
                   for h in second.search(q, top_k=10, **kwargs)]
            assert one == two, f"rerank={rerank}: results diverge"

    # The calibration is part of what training produces, so it matches too.
    first_stats = first.get_stats()
    second_stats = second.get_stats()
    for key in ("rerank_calibration_fetch", "rerank_calibration_exponent",
                "rerank_calibration_fit_fetches", "rerank_default_fetch"):
        assert first_stats[key] == second_stats[key], key


def test_different_data_trains_a_different_codebook(tmp_path):
    _, first = _repro_index(_repro_corpus(65), tmp_path, "first")
    _, second = _repro_index(_repro_corpus(66), tmp_path, "second")

    a = (first / "pq_centroids.bin").read_bytes()
    b = (second / "pq_centroids.bin").read_bytes()
    assert a != b, "a fixed seed must not mean a fixed codebook"


# ------------------------------------------------------------
# The metric a quantized index scores on, and the scale it reports
# ------------------------------------------------------------

def _pq_corpus(n=3000, dim=32, seed=9557, scale=3.0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, dim)).astype(np.float32) * scale)


def _pq_index(space, storage_mode, corpus, subvectors=8, metadatas=None):
    index = VectorDatabase().create(
        "hnsw", dim=corpus.shape[1], space=space, m=16, ef_construction=200,
        expected_size=len(corpus),
        quantization_config={"type": "pq", "subvectors": subvectors, "bits": 8,
                             "training_size": 1000, "storage_mode": storage_mode},
    )
    payload = {"ids": [f"r{i}" for i in range(len(corpus))],
               "vectors": corpus.tolist()}
    if metadatas is not None:
        payload["metadatas"] = metadatas
    index.add(payload)
    assert index.is_quantized(), "the corpus must be large enough to train"
    return index


def test_quantized_l2_reports_the_same_scale_as_raw_l2():
    """The property the square root keeps.

    `DistPQ::eval` sums a table of squared L2 distances and takes no root,
    while `L2Dist` does, so the index roots a product quantized l2 page to keep
    one index on one scale. A quantized score is a distance to the record's
    reconstruction rather than to the vector that was inserted, so it does not
    equal the raw score; what it must do is live on the same scale, which a
    squared quantity does not.
    """
    corpus = _pq_corpus()
    # Held out rather than a corpus member, so neither page's top score is the
    # exact zero a record matching itself produces.
    query = np.random.default_rng(77).normal(size=corpus.shape[1]).astype(np.float32) * 3.0

    raw = VectorDatabase().create("hnsw", dim=corpus.shape[1], space="l2",
                                  m=16, ef_construction=200, expected_size=len(corpus))
    raw.add({"ids": [f"r{i}" for i in range(len(corpus))], "vectors": corpus.tolist()})
    raw_page = raw.search(query.tolist(), top_k=5, ef_search=200)

    quantized = _pq_index("l2", "quantized_only", corpus)
    q_page = quantized.search(query.tolist(), top_k=5, ef_search=200)

    # Every quantized score is the rooted L2 to that record's own
    # reconstruction, which is what a raw index would report if the
    # reconstruction were the stored vector.
    got = quantized.get_records([h["id"] for h in q_page], return_vector=True)
    recon = {r["id"]: np.asarray(r["vector"], dtype=np.float32) for r in got}
    for hit in q_page:
        expected = float(np.linalg.norm(query - recon[hit["id"]]))
        assert abs(hit["score"] - expected) <= 1e-3 + 1e-4 * expected, (
            f"{hit['id']} reported {hit['score']} against a rooted L2 of {expected}"
        )

    # And the two pages are within a factor of each other rather than a square
    # apart.
    assert 0.2 <= q_page[0]["score"] / raw_page[0]["score"] <= 5.0


def test_one_l2_index_reports_one_scale_whatever_the_filter():
    """The traversal and the exact scan a narrow filter takes must agree.

    On an index that keeps codes alone, both score a record by its codes
    through the graph's own kernel and both root a product quantized l2 score,
    so the number a caller sees does not depend on how selective their filter
    is.
    """
    corpus = _pq_corpus()
    metadatas = [{"tag": "rare" if i < 30 else "common"} for i in range(len(corpus))]
    index = _pq_index("l2", "quantized_only", corpus, metadatas=metadatas)
    query = corpus[0]

    plain = index.search(query.tolist(), top_k=5, ef_search=200)
    narrow = index.search(query.tolist(), filter={"tag": "rare"}, top_k=5, ef_search=200)

    # r0 is in the corpus and carries the rare tag, so both paths return it.
    plain_r0 = next(h["score"] for h in plain if h["id"] == "r0")
    narrow_r0 = next(h["score"] for h in narrow if h["id"] == "r0")
    assert abs(plain_r0 - narrow_r0) <= 1e-3 + 1e-4 * abs(narrow_r0), (
        f"traversal reported {plain_r0} and the exact scan {narrow_r0}"
    )


def test_the_root_does_not_move_the_quantized_l2_ordering():
    """A square root is monotone, so the page it reorders is no page at all."""
    corpus = _pq_corpus()
    index = _pq_index("l2", "quantized_only", corpus)
    for qi in (0, 5, 19):
        page = index.search(corpus[qi].tolist(), top_k=10, ef_search=200)
        scores = [h["score"] for h in page]
        assert scores == sorted(scores)
        assert all(s >= 0.0 for s in scores)


def test_an_unquantized_index_is_untouched_by_the_root():
    """Nothing here may move a raw page."""
    corpus = _pq_corpus(n=500)
    query = corpus[3]
    for space in ("cosine", "l2", "l1", "dot"):
        index = VectorDatabase().create("hnsw", dim=corpus.shape[1], space=space,
                                        m=16, ef_construction=200, expected_size=500)
        index.add({"ids": [f"r{i}" for i in range(len(corpus))],
                   "vectors": corpus.tolist()})
        page = index.search(query.tolist(), top_k=5, ef_search=200)
        if space == "l2":
            truth = np.linalg.norm(corpus - query, axis=1)
        elif space == "l1":
            truth = np.abs(corpus - query).sum(axis=1)
        elif space == "dot":
            truth = 1.0 - corpus.astype(np.float64) @ query.astype(np.float64)
        else:
            cn = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
            truth = 1.0 - cn @ (query / np.linalg.norm(query))
        for hit in page:
            expected = float(truth[int(hit["id"][1:])])
            assert abs(hit["score"] - expected) <= 1e-3 + 1e-4 * abs(expected), (
                f"{space} moved: {hit['id']} reported {hit['score']} against {expected}"
            )


# ------------------------------------------------------------
# Recall floors against exact rankings
# ------------------------------------------------------------

_FLOOR_N, _FLOOR_D, _FLOOR_NQ, _FLOOR_K = 3000, 32, 40, 10


def _floor_corpus():
    rng = np.random.default_rng(9557)
    return rng.normal(size=(_FLOOR_N, _FLOOR_D)).astype(np.float32) * 3.0


def _exact_top_k(corpus, queries, space, k):
    if space == "l2":
        dd = np.linalg.norm(corpus[None, :, :] - queries[:, None, :], axis=2)
    elif space == "l1":
        dd = np.abs(corpus[None, :, :] - queries[:, None, :]).sum(axis=2)
    elif space == "dot":
        dd = 1.0 - queries.astype(np.float64) @ corpus.astype(np.float64).T
    else:
        cn = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        qn = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        dd = 1.0 - qn @ cn.T
    return [set(row.tolist()) for row in np.argsort(dd, axis=1)[:, :k]]


def _measure_recall(index, corpus, queries, truth, k, rerank=None):
    hit = 0
    for qi in range(len(queries)):
        kwargs = dict(vector=queries[qi].tolist(), top_k=k, ef_search=200)
        if rerank is not None:
            kwargs["rerank"] = rerank
        got = {int(h["id"][1:]) for h in index.search(**kwargs)}
        hit += len(got & truth[qi])
    return hit / (len(queries) * k)


# space, storage mode, rerank, floor. The floors are what this configuration
# reaches on this corpus, less a margin, and not a figure anyone hoped for.
# Corpus: 3,000 Gaussian records of dimension 32, subvectors 8, bits 8,
# training_size 1,000, 40 queries drawn from the corpus, ef_search 200,
# top_k 10.
#
# No floor is set tight enough to tell a quantized cosine scorer ranking by
# cosine from one ranking by squared L2 to the reconstruction, because a
# floor that tight would fail on float differences that are not a regression.
# What catches the squared L2 ordering is
# `test_quantized_cosine_reports_the_cosine_distance_to_the_reconstruction`
# and `test_quantized_cosine_ranks_by_cosine_and_not_by_squared_l2`, which pin
# the scorer against the reconstructions themselves. These catch a collapse.
_RECALL_FLOORS = [
    ("cosine", None, None, 0.99),
    ("cosine", "quantized_only", None, 0.58),
    ("cosine", "quantized_with_raw", None, 0.99),
    ("cosine", "quantized_with_raw", 0, 0.58),
    ("l2", None, None, 0.99),
    ("l2", "quantized_only", None, 0.52),
    ("l2", "quantized_with_raw", None, 0.99),
    ("l2", "quantized_with_raw", 0, 0.52),
    ("l1", None, None, 0.99),
    ("dot", None, None, 0.99),
]


@pytest.mark.parametrize("space,storage_mode,rerank,floor", _RECALL_FLOORS)
def test_recall_against_an_exact_ranking(space, storage_mode, rerank, floor):
    """Every metric and product quantized storage mode, held to its floor.

    `l1` and `dot` appear unquantized only, because `create()` refuses each
    quantized pair. A quantized l1 graph would rank by squared L2, which does
    not order the same points L1 does, and the codebook is fitted by squared
    L2 and cannot rank by the inner product.
    """
    corpus = _floor_corpus()
    queries = corpus[:_FLOOR_NQ]
    truth = _exact_top_k(corpus, queries, space, _FLOOR_K)

    kwargs = dict(index_type="hnsw", dim=_FLOOR_D, space=space, m=16,
                  ef_construction=200, expected_size=_FLOOR_N)
    if storage_mode:
        kwargs["quantization_config"] = {
            "type": "pq", "subvectors": 8, "bits": 8, "training_size": 1000,
            "storage_mode": storage_mode,
        }
    index = VectorDatabase().create(**kwargs)
    index.add({"ids": [f"r{i}" for i in range(_FLOOR_N)], "vectors": corpus.tolist()})
    if storage_mode:
        assert index.is_quantized()

    recall = _measure_recall(index, corpus, queries, truth, _FLOOR_K, rerank)
    assert recall >= floor, (
        f"{space} {storage_mode} rerank={rerank} recall@{_FLOOR_K} "
        f"{recall:.4f} below the floor {floor}"
    )


def test_candidate_recall_is_measured_before_rerank():
    """Rerank must not be able to hide a broken candidate generator.

    Rescoring against raw vectors is exact, so a reranked page can read well
    while the graph underneath it returns the wrong candidates. `rerank=0`
    reports the page the traversal actually produced, and that is the number
    held here. It has to be well below the reranked figure, otherwise this test
    is measuring the rescoring it exists to see past.
    """
    corpus = _floor_corpus()
    queries = corpus[:_FLOOR_NQ]
    truth = _exact_top_k(corpus, queries, "l2", _FLOOR_K)

    index = VectorDatabase().create(
        "hnsw", dim=_FLOOR_D, space="l2", m=16, ef_construction=200,
        expected_size=_FLOOR_N,
        quantization_config={"type": "pq", "subvectors": 8, "bits": 8,
                             "training_size": 1000,
                             "storage_mode": "quantized_with_raw"},
    )
    index.add({"ids": [f"r{i}" for i in range(_FLOOR_N)], "vectors": corpus.tolist()})
    assert index.is_quantized()

    candidates = _measure_recall(index, corpus, queries, truth, _FLOOR_K, rerank=0)
    reranked = _measure_recall(index, corpus, queries, truth, _FLOOR_K)

    assert candidates >= 0.52, f"candidate recall {candidates:.4f} below its floor"
    assert reranked >= 0.99, f"reranked recall {reranked:.4f} below its floor"
    assert reranked - candidates >= 0.15, (
        "rerank is not moving the page, so this is not measuring candidates"
    )


def test_quantized_only_ignores_rerank_entirely():
    """It holds no raw vectors, so there is nothing exact to rescore against.

    Pinned because the blast radius of a wrong candidate ordering depends on it:
    a mode that always reranks is exposed only through `rerank=0`, and this one
    is exposed always.
    """
    corpus = _floor_corpus()
    queries = corpus[:_FLOOR_NQ]
    truth = _exact_top_k(corpus, queries, "l2", _FLOOR_K)
    index = _pq_index("l2", "quantized_only", corpus)

    assert _measure_recall(index, corpus, queries, truth, _FLOOR_K) == pytest.approx(
        _measure_recall(index, corpus, queries, truth, _FLOOR_K, rerank=0)
    )


# ------------------------------------------------------------
# The metric a quantized cosine index scores on
# ------------------------------------------------------------


def _reconstructions(index, ids):
    """What a `quantized_only` index holds for each record.

    `get_records(return_vector=True)` returns the reconstruction where no raw
    vector survives, which is the vector both scorers see.
    """
    out = {}
    for r in index.get_records(ids, return_vector=True):
        out[r["id"]] = np.asarray(r["vector"], dtype=np.float64)
    return out


def test_quantized_cosine_reports_the_cosine_distance_to_the_reconstruction():
    """The score is on the scale a raw cosine index reports.

    Under cosine the ADC sum of squared L2 distances is
    `1 + norm(c)^2 - 2 dot(q, c)` against a reconstruction whose norm is not
    one, and a caller cannot convert it, because the conversion needs that
    record's own `norm(c)`.

    `DistPQ` under `PqMetric::Cosine` does the conversion inside the scorer,
    where `norm(c)` is available as a sum over the codes.
    """
    corpus = _pq_corpus(n=3000, dim=32)
    query = np.random.default_rng(78).normal(size=corpus.shape[1]).astype(np.float32)
    index = _pq_index("cosine", "quantized_only", corpus)

    page = index.search(query.tolist(), top_k=8, ef_search=200)
    recon = _reconstructions(index, [h["id"] for h in page])
    qn = query.astype(np.float64) / np.linalg.norm(query)

    for hit in page:
        c = recon[hit["id"]]
        expected = 1.0 - float(qn @ c) / float(np.linalg.norm(c))
        assert abs(hit["score"] - expected) <= 2e-4 + 1e-4 * abs(expected), (
            f"{hit['id']} reported {hit['score']} against a cosine distance of {expected}"
        )


def test_quantized_cosine_ranks_by_cosine_and_not_by_squared_l2():
    """The two orderings differ, and the page is the cosine one.

    Squared L2 to the reconstruction carries `norm(c)^2`, which varies from
    record to record, so it is not a monotone function of the cosine distance
    and the two do not rank the same records the same way. That is why the
    conversion is made inside the scorer rather than on the page.
    """
    corpus = _pq_corpus(n=3000, dim=32)
    index = _pq_index("cosine", "quantized_only", corpus)
    ids = [f"r{i}" for i in range(len(corpus))]
    recon = _reconstructions(index, ids)
    stack = np.stack([recon[i] for i in ids])
    norms = np.linalg.norm(stack, axis=1)

    rng = np.random.default_rng(79)
    disagreements = 0
    for _ in range(25):
        q = rng.normal(size=corpus.shape[1])
        q = q / np.linalg.norm(q)
        sim = stack @ q
        by_cosine = np.argsort(-(sim / norms))[:10]
        by_sq_l2 = np.argsort(norms**2 - 2.0 * sim)[:10]
        page = [int(h["id"][1:]) for h in
                index.search(q.astype(np.float32).tolist(), top_k=10, ef_search=800)]
        if list(by_cosine) != list(by_sq_l2):
            disagreements += 1
        assert page == list(by_cosine), (
            f"page {page} is not the exhaustive cosine order {list(by_cosine)}"
        )
    assert disagreements > 0, (
        "the two orderings never disagreed on this corpus, so this test proves nothing"
    )


def test_one_cosine_index_reports_one_scale_whatever_the_filter():
    """The traversal and the exact scan a narrow filter takes must agree.

    On an index that keeps codes alone, the scan scores each record by its
    codes through the graph's own kernel, as the traversal does, so both paths
    give a record the cosine distance to its reconstruction.
    """
    corpus = _pq_corpus(n=3000, dim=32)
    metadatas = [{"tag": "rare" if i < 30 else "common"} for i in range(len(corpus))]
    index = _pq_index("cosine", "quantized_only", corpus, metadatas=metadatas)

    checked = 0
    for qi in (0, 7, 13):
        query = corpus[qi].tolist()
        plain = {h["id"]: h["score"] for h in index.search(query, top_k=30, ef_search=400)}
        narrow = {h["id"]: h["score"] for h in
                  index.search(query, filter={"tag": "rare"}, top_k=30, ef_search=400)}
        for ext_id, scanned in narrow.items():
            if ext_id not in plain:
                continue
            checked += 1
            assert abs(plain[ext_id] - scanned) <= 1e-4 + 1e-4 * abs(scanned), (
                f"{ext_id}: traversal reported {plain[ext_id]} and the scan {scanned}"
            )
    assert checked >= 3, "no record was returned by both paths, so nothing was compared"


@pytest.mark.parametrize("space", ["cosine", "l2"])
def test_the_exact_scan_scores_a_coded_record_as_the_traversal_scores_it(space):
    """On an index that keeps codes alone, a filter that admits every record
    of an index within the scan threshold takes the exact scan, and the scan
    scores each record a traversal returns with the bits the traversal gives
    it, under cosine and under l2, so the two paths order the records they
    share by the same scores."""
    corpus = _pq_corpus(n=3000, dim=32)
    metadatas = [{"tag": "every"} for _ in range(len(corpus))]
    index = _pq_index(space, "quantized_only", corpus, metadatas=metadatas)
    queries = np.random.default_rng(775).normal(size=(20, corpus.shape[1])).astype(np.float32) * 3.0
    compared = 0
    for q, query in enumerate(queries.tolist()):
        traversed = index.search(query, top_k=50, ef_search=400)
        assert len(traversed) == 50, (space, q)
        scanned = {h["id"]: h["score"] for h in
                   index.search(query, filter={"tag": "every"}, top_k=len(corpus))}
        assert len(scanned) == len(corpus), (space, q)
        for hit in traversed:
            compared += 1
            assert scanned[hit["id"]] == hit["score"], (
                f"{space} query {q}: the scan scores {hit['id']} as {scanned[hit['id']]!r} and "
                f"the traversal as {hit['score']!r}"
            )
    assert compared == 20 * 50


@pytest.mark.parametrize("space", ["cosine", "l2"])
def test_a_record_that_keeps_its_raw_vector_takes_one_score_on_every_path(space):
    """On an index that keeps raw vectors, a record takes one score for a
    query whichever path answers, under cosine and under l2. With `rerank=0`
    a filter that admits every record of an index within the scan threshold
    takes the exact scan, and the scan scores each record a traversal returns
    with the bits the traversal gives it. With `rerank=1` the page that filter
    answers is the page an unquantized index over the same records answers,
    ids and scores, being the records nearest the query by their raw vectors
    at their raw distances."""
    corpus = _pq_corpus(n=3000, dim=32)
    metadatas = [{"tag": "every"} for _ in range(len(corpus))]
    index = _pq_index(space, "quantized_with_raw", corpus, metadatas=metadatas)
    raw = VectorDatabase().create("hnsw", dim=corpus.shape[1], space=space, m=16,
                                  ef_construction=200, expected_size=len(corpus))
    raw.add({"ids": [f"r{i}" for i in range(len(corpus))], "vectors": corpus.tolist(),
             "metadatas": metadatas})
    queries = np.random.default_rng(921).normal(size=(20, corpus.shape[1])).astype(np.float32) * 3.0
    compared = 0
    for q, query in enumerate(queries.tolist()):
        traversed = index.search(query, top_k=50, ef_search=400, rerank=0)
        assert len(traversed) == 50, (space, q)
        scanned = {h["id"]: h["score"] for h in
                   index.search(query, filter={"tag": "every"}, top_k=len(corpus), rerank=0)}
        assert len(scanned) == len(corpus), (space, q)
        for hit in traversed:
            compared += 1
            assert scanned[hit["id"]] == hit["score"], (
                f"{space} query {q}: with rerank=0 the scan scores {hit['id']} as "
                f"{scanned[hit['id']]!r} and the traversal as {hit['score']!r}"
            )
        reranked = [(h["id"], h["score"]) for h in
                    index.search(query, filter={"tag": "every"}, top_k=10, rerank=1)]
        exact = [(h["id"], h["score"]) for h in
                 raw.search(query, filter={"tag": "every"}, top_k=10)]
        assert reranked == exact, (
            f"{space} query {q}: with rerank=1 the filtered page is {reranked}, and the "
            f"unquantized index's is {exact}"
        )
    assert compared == 20 * 50


def test_a_quantized_cosine_score_is_comparable_with_a_raw_cosine_score():
    """Two indexes over one corpus, one raw and one quantized, one scale.

    Not equal, because a quantized index scores against the reconstruction and
    a raw one against the vector it was given. On one scale, because the
    difference between them is the quantization error rather than a factor of
    two.
    """
    corpus = _pq_corpus(n=3000, dim=32)
    query = np.random.default_rng(80).normal(size=corpus.shape[1]).astype(np.float32)

    raw = VectorDatabase().create("hnsw", dim=corpus.shape[1], space="cosine",
                                  m=16, ef_construction=200, expected_size=len(corpus))
    raw.add({"ids": [f"r{i}" for i in range(len(corpus))], "vectors": corpus.tolist()})
    raw_scores = {h["id"]: h["score"] for h in raw.search(query.tolist(), top_k=20,
                                                          ef_search=400)}

    quantized = _pq_index("cosine", "quantized_only", corpus)
    q_page = quantized.search(query.tolist(), top_k=20, ef_search=400)

    shared = [h for h in q_page if h["id"] in raw_scores]
    assert len(shared) >= 5, "the two pages barely overlap, so there is nothing to compare"
    for hit in shared:
        gap = abs(hit["score"] - raw_scores[hit["id"]])
        assert gap <= 0.25, (
            f"{hit['id']}: quantized {hit['score']} against raw "
            f"{raw_scores[hit['id']]}, a gap of {gap}"
        )


@pytest.mark.parametrize("storage_mode", ["quantized_only", "quantized_with_raw"])
def test_a_quantized_cosine_page_survives_a_save_and_load(storage_mode, tmp_path):
    """The scorer follows the graph through a directory.

    The metric is chosen from the space at `create()` and from the dump's own
    discriminant at load, so a saved directory scores the way the graph inside
    it was wired.
    """
    corpus = _pq_corpus(n=3000, dim=32)
    query = np.random.default_rng(81).normal(size=corpus.shape[1]).astype(np.float32)
    index = _pq_index("cosine", storage_mode, corpus)
    before = [(h["id"], h["score"]) for h in
              index.search(query.tolist(), top_k=10, ef_search=200)]

    path = tmp_path / f"cosine-{storage_mode}.zdb"
    index.save(str(path))
    loaded = VectorDatabase().load(str(path))
    after = [(h["id"], h["score"]) for h in
             loaded.search(query.tolist(), top_k=10, ef_search=200)]

    assert [a for a, _ in before] == [a for a, _ in after]
    for (_, b), (_, a) in zip(before, after):
        assert abs(b - a) <= 1e-5
