//! What holds ZeusDB's graph to its own properties.
//!
//! Until 0.7.0 this file was `parity.rs` and every test in it compared a ZeusDB
//! structure against the vendored `Hnsw` on one topology, over the traversal in
//! the traversal, the insert and the real data harness. That
//! comparison is gone with the crate it compared against, and what is left is
//! the part that never needed a second implementation.
//!
//! **The strongest evidence for the port does not survive here.** The two
//! builders were compared edge for edge over 18,400 nodes and 352,323 edges, and
//! the two traversals over 45,465 pages of real data. Neither comparison can be
//! written without a reference. What holds the graph now is the
//! round trip, the loader's rejections, the memory arithmetic, the sort tie
//! order, the level stream against a recorded golden vector, the reservation
//! cap, the seam wiring, the eight graph guards in `guard_tests`, and the
//! Python-level suite over real data. A change to the insert is provable
//! against ZeusDB's own recorded behaviour and not against an independent
//! builder.

use super::dump::{
    parse_dump, write_dump, DumpElement, Expected, GraphKind, ParsedDump, DUMP_FILENAME,
};
use super::dump::{LoadedEdge, LoadedPoint, PointId, NB_LAYER_MAX};
use super::levels::{LevelGenerator, DEFAULT_LEVEL_SEED};
use super::mutable::{reserved_records, MutableGraph, RESERVE_BYTES};
use super::store::VectorStore;
use super::traverse::LAYERS;
use super::{
    restore_graph, restore_int8_graph, Distance, DumpBounds, Record, Restored, VectorGraph,
};
use crate::distance::{CosineDist, DotDist, L1Dist, L2Dist};
use crate::distance::{DistPQ, Int8Dist, Int8Metric, PqMetric};
use crate::int8::Int8Codec;
use crate::pq::PQ;
use crate::space::Position;
use crate::storage::FsDir;
use std::collections::BTreeMap;
use std::sync::Arc;

type BoxedFilter = Box<dyn Fn(&usize) -> bool>;

// ============================================================================
// SMALL GRAPH FIXTURES
// ============================================================================

/// Deterministic pseudo-random vectors, the generator the dump tests use.
fn sample_vectors(records: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed | 1;
    (0..records)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 40) as f32 / 16_777_216.0 - 0.5
                })
                .collect()
        })
        .collect()
}

/// The same, unit normalised, which is what the cosine path holds.
fn unit_sample_vectors(records: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    sample_vectors(records, dim, seed)
        .into_iter()
        .map(|mut v| {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in v.iter_mut() {
                *x /= norm;
            }
            v
        })
        .collect()
}

/// Build a graph by sequential insertion, which is the shipped build path.
fn build<T, D>(
    data: &[Vec<T>],
    m: usize,
    ef_construction: usize,
    dist: D,
) -> (MutableGraph<T, D>, VectorStore<T>)
where
    T: Clone + Send + Sync + PartialEq,
    D: Distance<T> + Send + Sync,
{
    let dim = data.first().map_or(1, Vec::len);
    let scale = LevelGenerator::default_scale(m);
    let mut levels = LevelGenerator::new(scale, LAYERS);
    let (mut graph, mut store) =
        MutableGraph::new(dim, m, ef_construction, scale, data.len().max(1), dist)
            .expect("the fixture parameters are inside the accepted range");
    for (id, values) in data.iter().enumerate() {
        graph.insert(&mut store, values.as_slice(), id, &mut levels);
    }
    (graph, store)
}

/// Round a built graph through the dump writer and reader, which is the
/// topology source the production loader uses, and hand the parse back.
fn parsed_topology<T, D>(
    graph: &MutableGraph<T, D>,
    store: &VectorStore<T>,
    kind: GraphKind,
) -> ParsedDump<T>
where
    T: Clone + Send + Sync + DumpElement,
    D: Distance<T> + Send + Sync,
{
    let dir = tempfile::tempdir().unwrap();
    write_dump(
        &graph.dump_view(store),
        kind,
        &FsDir::new(dir.path()),
        DUMP_FILENAME,
    )
    .unwrap();
    let expected = Expected {
        kind,
        dimension: graph.dim(),
        m: graph.m(),
        ef_construction: graph.ef_construction(),
        min_nodes: 0,
        // Every test graph here inserts under ids 0 to n - 1, so the node count
        // is a ceiling every one of them clears.
        max_origin_id: graph.nb_points(),
        version: 2,
    };
    parse_dump::<T>(&FsDir::new(dir.path()), DUMP_FILENAME, &expected).unwrap()
}

// ============================================================================
// THE STRUCTURE
// ============================================================================

/// The parameters construction needs survive the load unchanged.
#[test]
fn the_mutable_graph_keeps_the_construction_parameters() {
    let data = sample_vectors(300, 8, 0x78_0a);
    let (built, built_store) = build(&data, 24, 80, CosineDist {});
    let parsed = parsed_topology(&built, &built_store, GraphKind::Cosine);
    let entry = parsed.entry;
    let scale = parsed.level_scale;
    let mutable = MutableGraph::from_loaded(
        parsed.points_by_layer,
        entry,
        parsed.m,
        parsed.ef_construction,
        scale,
        CosineDist {},
    )
    .unwrap()
    .0;
    assert_eq!(mutable.nb_points(), 300);
    assert_eq!(mutable.m(), 24);
    assert_eq!(mutable.ef_construction(), 80);
    assert_eq!(mutable.level_scale(), scale);
    assert_eq!(mutable.entry_point_id(), entry);
    assert_eq!(mutable.dim(), 8);
    // A loaded graph numbers its nodes in dump order, which is layer major, so
    // every node's level is the layer it arrived in and the levels are
    // non-decreasing across the arena.
    let mut previous = 0u8;
    for node in 0..mutable.nb_points() as u32 {
        let level = mutable.level(node);
        assert!(level >= previous);
        previous = level;
    }
}

/// Every rejection the loading constructor makes, made here, plus the one rule
/// this layout adds and the residue rule it keeps.
#[test]
fn the_mutable_loader_refuses_malformed_topology() {
    let point = |neighbours: Vec<Vec<LoadedEdge>>| LoadedPoint {
        origin_id: 0,
        data: vec![0.0f32, 1.0],
        neighbours,
    };
    let refuse = |points: Vec<Vec<LoadedPoint<f32>>>, entry: PointId, needle: &str| {
        let error = MutableGraph::from_loaded(points, entry, 16, 64, 0.36, CosineDist {})
            .err()
            .expect("a malformed topology must be refused");
        assert!(error.contains(needle), "{}", error);
    };

    refuse(vec![], PointId(0, 0), "between 1 and");
    refuse(vec![vec![]], PointId(0, 0), "no entry point");
    refuse(
        vec![vec![point(vec![])]],
        PointId(0, 5),
        "no point is there",
    );
    refuse(
        vec![vec![point(vec![])]],
        PointId(3, 0),
        "no point is there",
    );
    refuse(
        vec![vec![
            point(vec![]),
            LoadedPoint {
                origin_id: 1,
                data: vec![0.0f32; 3],
                neighbours: vec![],
            },
        ]],
        PointId(0, 0),
        "holds 3 values",
    );
    refuse(
        vec![vec![point(vec![vec![LoadedEdge {
            target: PointId(9, 0),
            distance: 0.5,
        }]])]],
        PointId(0, 0),
        "that layer holds",
    );
    refuse(
        vec![vec![point(vec![vec![LoadedEdge {
            target: PointId(0, 7),
            distance: 0.5,
        }]])]],
        PointId(0, 0),
        "that layer holds",
    );
    refuse(
        vec![vec![point(vec![vec![LoadedEdge {
            target: PointId(0, 0),
            distance: f32::NAN,
        }]])]],
        PointId(0, 0),
        "carries a distance",
    );

    // The rule this layout adds: a list longer than its slab. The insert never
    // produces one, since it shrinks past the cap under the same guard that
    // grew it, so this is a dump no ZeusDB save wrote.
    let long: Vec<Vec<LoadedPoint<f32>>> = vec![vec![LoadedPoint {
        origin_id: 0,
        data: vec![0.0f32, 1.0],
        neighbours: vec![(0..6)
            .map(|_| LoadedEdge {
                target: PointId(0, 0),
                distance: 0.5,
            })
            .collect()],
    }]];
    let error = MutableGraph::from_loaded(long, PointId(0, 0), 2, 64, 0.36, CosineDist {})
        .err()
        .expect("a list longer than its slab must be refused");
    assert!(error.contains("and a list holds 5"), "{}", error);

    // And the overflow slot itself is representable, which is the state the
    // guarded pop works in: `2 * m + 1` entries at layer zero.
    let full: Vec<Vec<LoadedPoint<f32>>> = vec![vec![LoadedPoint {
        origin_id: 0,
        data: vec![0.0f32, 1.0],
        neighbours: vec![(0..5)
            .map(|_| LoadedEdge {
                target: PointId(0, 0),
                distance: 0.5,
            })
            .collect()],
    }]];
    let held = MutableGraph::from_loaded(full, PointId(0, 0), 2, 64, 0.36, CosineDist {})
        .unwrap()
        .0;
    assert_eq!(held.nb_edges(), 5);

    // A list above its owner's level is kept rather than dropped, which is what
    // makes the structure a lossless image of the file.
    let above = vec![vec![point(vec![
        vec![],
        vec![LoadedEdge {
            target: PointId(0, 0),
            distance: 0.5,
        }],
    ])]];
    let mutable = MutableGraph::from_loaded(above, PointId(0, 0), 16, 64, 0.36, CosineDist {})
        .unwrap()
        .0;
    assert_eq!(mutable.nb_edges(), 0);
    assert_eq!(mutable.above_level_edges(), 1);

    let ok = || vec![vec![point(vec![])]];
    assert!(MutableGraph::from_loaded(ok(), PointId(0, 0), 0, 64, 0.36, CosineDist {}).is_err());
    assert!(MutableGraph::from_loaded(ok(), PointId(0, 0), 300, 64, 0.36, CosineDist {}).is_err());
    assert!(
        MutableGraph::from_loaded(ok(), PointId(0, 0), 16, 64, f64::NAN, CosineDist {}).is_err()
    );
    assert!(MutableGraph::from_loaded(ok(), PointId(0, 0), 16, 64, -1.0, CosineDist {}).is_err());
}

/// The memory figure is exact arithmetic over the buffers, so the documented
/// per-node arithmetic can be checked rather than believed.
#[test]
fn the_mutable_memory_figure_is_exact() {
    const M: usize = 8;
    const DIM: usize = 12;
    let data = sample_vectors(500, DIM, 0x78_0b);
    let (built, built_store) = build(&data, M, 32, CosineDist {});
    let parsed = parsed_topology(&built, &built_store, GraphKind::Cosine);
    let layer_lens: Vec<usize> = parsed.points_by_layer.iter().map(Vec::len).collect();
    let mutable = MutableGraph::from_loaded(
        parsed.points_by_layer,
        parsed.entry,
        parsed.m,
        parsed.ef_construction,
        parsed.level_scale,
        CosineDist {},
    )
    .unwrap()
    .0;

    let nodes = mutable.nb_points();
    let mut expected = std::mem::size_of_val(&mutable);
    // Per node, beside the vector: the origin id, the level, the layer zero
    // length, the layer zero inbound counter, the first upper list and the span.
    expected += nodes * std::mem::size_of::<usize>();
    expected += nodes;
    expected += nodes * std::mem::size_of::<u16>();
    expected += nodes * std::mem::size_of::<u32>();
    expected += nodes * std::mem::size_of::<u32>();
    expected += nodes;
    // The position each node holds its record at, one per node.
    expected += nodes * std::mem::size_of::<u32>();
    // No vector. The store is a separate object and its bytes are its own; see
    // `VectorStore::memory_bytes`.
    // The layer zero slabs, `2 * m + 1` targets each and no distance.
    expected += nodes * (2 * M + 1) * std::mem::size_of::<u32>();
    // One word per upper list, whatever the list holds.
    let lists = mutable.nb_upper_lists();
    expected += lists * std::mem::size_of::<u32>();
    // Per wide list: its offset, its length and its inbound counter, being
    // ten bytes, and its `m + 1` slots of one target each.
    let wide = mutable.nb_wide_lists();
    expected += wide * std::mem::size_of::<u32>();
    expected += wide * std::mem::size_of::<u16>();
    expected += wide * std::mem::size_of::<u32>();
    expected += mutable.upper_slots() * std::mem::size_of::<u32>();
    assert_eq!(mutable.memory_bytes(), expected);
    assert_eq!(
        mutable.upper_slots(),
        wide * (M + 1),
        "every wide list holds m + 1 slots and nothing else holds a slot"
    );
    // A loaded list at or below its owner's level is wide unless it holds no
    // entry and no entry names its owner there, every list above it is one
    // word until the entry point chain promotes it, and a descent residue list
    // is one word holding its one edge. This fixture holds no empty list at or
    // below a level, so every list at or below its owner's level is wide here,
    // which the count against the levels below relies on.
    let (empty, single, wide_words) = mutable.word_census();
    assert_eq!(empty + single + wide_words, lists);
    assert!(
        single <= mutable.above_level_edges(),
        "{} words hold one edge and {} edges sit above their owner's level",
        single,
        mutable.above_level_edges()
    );

    // Every layer holds the points drawn at exactly that level, and the span a
    // node needs runs above it, so the list count exceeds what the levels alone
    // predict. That gap is what the layout accounts for.
    let by_level: usize = layer_lens
        .iter()
        .enumerate()
        .map(|(layer, len)| layer * len)
        .sum();
    assert!(
        wide >= by_level,
        "{} wide lists against {} lists at or below their owner's level",
        wide,
        by_level
    );
    println!(
        "mutable memory nodes {} edges {} above-level {} upper words {} (levels alone \
         predict {}) empty {} single {} wide lists {} of which promoted {} slots {} \
         bytes {} per_node {:.2}",
        nodes,
        mutable.nb_edges(),
        mutable.above_level_edges(),
        lists,
        by_level,
        empty,
        single,
        wide,
        wide - by_level,
        mutable.upper_slots(),
        mutable.memory_bytes(),
        mutable.memory_bytes() as f64 / nodes as f64
    );
}

/// The concurrency shape the design states: shareable across the threads a
/// released-GIL search runs on.
#[test]
fn the_mutable_graph_is_send_and_sync() {
    fn assert_send_sync<X: Send + Sync>() {}
    assert_send_sync::<MutableGraph<f32, CosineDist>>();
    assert_send_sync::<MutableGraph<f32, L2Dist>>();
    assert_send_sync::<MutableGraph<f32, L1Dist>>();
    assert_send_sync::<MutableGraph<u8, DistPQ>>();
}

/// A complete graph, searched down every metric.
///
/// # Why it is this small
///
/// Sixteen records at four dimensions with `m` at eight is small enough that
/// every node is a neighbour of every other, so the traversal reaches the whole
/// record set whatever order it walks. That makes the page a statement about
/// the scoring alone, which the 300 record graphs elsewhere in this module
/// cannot isolate, because there a wrong page is equally consistent with a
/// scorer that is wrong and with a traversal that did not reach the record.
///
/// The search is also the only way to reach
/// [`super::traverse::prefetch_vectors`], which holds one of this crate's two
/// `unsafe` blocks, so the pointer arithmetic in that block runs here.
///
/// # What it asserts
///
/// A page of the right length, in ascending distance, holding no record twice,
/// and the query finding itself first at distance zero. Asserted for all three
/// metrics against the one record set.
#[test]
fn a_complete_graph_returns_an_exact_page_on_every_metric() {
    const N: usize = 16;
    const DIM: usize = 4;

    let data = unit_sample_vectors(N, DIM, 0x71_11);
    let (cosine, cosine_store) = build(&data, 8, 16, CosineDist {});
    let (l2, l2_store) = build(&data, 8, 16, L2Dist {});
    let (l1, l1_store) = build(&data, 8, 16, L1Dist {});

    for (name, page) in [
        (
            "cosine",
            cosine.search(&cosine_store, &data[0], 5, N, None::<&BoxedFilter>),
        ),
        (
            "l2",
            l2.search(&l2_store, &data[0], 5, N, None::<&BoxedFilter>),
        ),
        (
            "l1",
            l1.search(&l1_store, &data[0], 5, N, None::<&BoxedFilter>),
        ),
    ] {
        assert_eq!(page.len(), 5, "{name} returned {} hits", page.len());
        assert_eq!(page[0].position, 0, "{name} did not find the query itself");
        assert!(
            page[0].distance.abs() < 1e-5,
            "{name} scored the query against itself at {}",
            page[0].distance
        );
        for pair in page.windows(2) {
            assert!(
                pair[0].distance <= pair[1].distance,
                "{name} page is not ascending: {:?}",
                page.iter().map(|hit| hit.distance).collect::<Vec<_>>()
            );
        }
        let mut ids: Vec<usize> = page.iter().map(|hit| hit.position).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), page.len(), "{name} returned a record twice");
    }
}

/// What a non-finite query does if one ever reaches the traversal.
///
/// Every ZeusDB entry point rejects it first, so this documents the behaviour
/// rather than supporting it. An infinite query traverses and returns a page.
/// So does a NaN query, since every distance it gives is not a number and
/// orders as the farthest, so every score on its page is infinity.
#[test]
fn a_non_finite_query_traverses_and_returns_a_page() {
    let data = sample_vectors(400, 8, 0x77_09);
    let (graph, store) = build(&data, 16, 48, L2Dist {});

    let infinite = vec![f32::INFINITY; 8];
    let page = graph.search(&store, &infinite, 10, 20, None::<&BoxedFilter>);
    assert_eq!(page.len(), 10, "an infinite query still returns a page");
    assert!(
        page.iter().all(|hit| hit.distance.is_infinite()),
        "every score of an infinite query is infinite"
    );

    let nan = vec![f32::NAN; 8];
    let page = graph.search(&store, &nan, 10, 20, None::<&BoxedFilter>);
    assert_eq!(page.len(), 10, "a NaN query returns a page");
    assert!(
        page.iter().all(|hit| hit.distance == f32::INFINITY),
        "every score of a NaN query is infinity"
    );
}

/// A row whose inner product with a query passes what a float32 holds with
/// both signs is at a distance that is not a number, which orders as the
/// farthest. The graph is built over such rows and others, and a search
/// answers with no such row ahead of a row at a distance that is a number,
/// every score a number or infinity. A row of 1e38 and -1e38 and a query of
/// 1e10 give the two infinities in two lanes of the dot kernel.
#[test]
fn a_distance_that_is_not_a_number_orders_as_the_farthest() {
    let mut data = sample_vectors(400, 8, 0x0238_b001);
    for row in data.iter_mut().take(4) {
        row[0] = 1e38;
        row[1] = -1e38;
    }
    let (graph, store) = build(&data, 16, 48, DotDist {});
    let mut query = vec![0.0f32; 8];
    query[0] = 1e10;
    query[1] = 1e10;
    for ef in [10, 48, 400] {
        let page = graph.search(&store, &query, 10, ef, None::<&BoxedFilter>);
        assert!(!page.is_empty(), "ef {ef}: the search answers");
        assert!(
            page.iter().all(|hit| !hit.distance.is_nan()),
            "ef {ef}: no score on the page is NaN"
        );
        assert!(
            page.windows(2)
                .all(|pair| pair[0].distance <= pair[1].distance),
            "ef {ef}: the page is ordered"
        );
        let first_overflowed = page.iter().position(|hit| hit.position < 4);
        if let Some(at) = first_overflowed {
            assert!(
                page[at..].iter().all(|hit| hit.distance == f32::INFINITY),
                "ef {ef}: a row past what a float32 holds ranks after every number"
            );
        }
    }
    let every = graph.search(&store, &query, 400, 400, None::<&BoxedFilter>);
    assert!(
        every
            .iter()
            .all(|hit| hit.position >= 4 || hit.distance == f32::INFINITY),
        "a row whose distance is not a number scores as infinity"
    );
}

// ============================================================================
// THE DUMP ROUND TRIP
// ============================================================================

/// The dump of `graph` at `version`, written into `dir`.
fn write_at<T, D>(
    graph: &MutableGraph<T, D>,
    store: &VectorStore<T>,
    kind: GraphKind,
    dir: &std::path::Path,
    version: u32,
) where
    T: Clone + Send + Sync + DumpElement,
    D: Distance<T> + Send + Sync,
{
    let view = graph.dump_view(store);
    match version {
        1 => super::dump::v1::write_dump(&view, kind, &FsDir::new(dir), DUMP_FILENAME),
        _ => write_dump(&view, kind, &FsDir::new(dir), DUMP_FILENAME),
    }
    .unwrap();
}

/// Write a graph out at `version`, load it into the structure, write it out
/// again, and compare the two files byte for byte.
fn round_trip<T, D>(
    built: &MutableGraph<T, D>,
    built_store: &VectorStore<T>,
    kind: GraphKind,
    dist: impl Fn() -> D,
    version: u32,
) -> (usize, usize)
where
    T: Clone + Send + Sync + DumpElement,
    D: Distance<T> + Send + Sync,
{
    let first = tempfile::tempdir().unwrap();
    write_at(built, built_store, kind, first.path(), version);
    let expected = Expected {
        kind,
        dimension: built.dim(),
        m: built.m(),
        ef_construction: built.ef_construction(),
        min_nodes: 0,
        max_origin_id: built.nb_points(),
        version,
    };
    let parsed = parse_dump::<T>(&FsDir::new(first.path()), DUMP_FILENAME, &expected).unwrap();
    let (mutable, mutable_store) = MutableGraph::from_loaded(
        parsed.points_by_layer,
        parsed.entry,
        parsed.m,
        parsed.ef_construction,
        parsed.level_scale,
        dist(),
    )
    .unwrap();
    let second = tempfile::tempdir().unwrap();
    write_at(&mutable, &mutable_store, kind, second.path(), version);

    let before = std::fs::read(first.path().join(DUMP_FILENAME)).unwrap();
    let after = std::fs::read(second.path().join(DUMP_FILENAME)).unwrap();
    assert_eq!(
        before.len(),
        after.len(),
        "the dump changed length, {} against {}",
        before.len(),
        after.len()
    );
    let differing = before
        .iter()
        .zip(after.iter())
        .filter(|(a, b)| a != b)
        .count();
    let first_difference = before.iter().zip(after.iter()).position(|(a, b)| a != b);
    assert_eq!(
        differing, 0,
        "{} bytes differ, first at offset {:?}",
        differing, first_difference
    );
    (before.len(), mutable.above_level_edges())
}

/// A dump loaded into the structure and written back out is the same file, byte
/// for byte, on every configuration the small tests cover, at both versions.
///
/// This is what makes the structure a lossless image of the file rather than a
/// lossy one, and it is why the descent residue is stored. Without it the
/// second file would be shorter by exactly the residue edges.
#[test]
fn a_dump_round_trips_through_the_mutable_graph() {
    for version in [1, 2] {
        round_trips_at(version);
    }
}

fn round_trips_at(version: u32) {
    let (cosine, cosine_store) = build(&sample_vectors(1500, 24, 0x78_01), 16, 64, CosineDist {});
    let (bytes, residue) = round_trip(
        &cosine,
        &cosine_store,
        GraphKind::Cosine,
        || CosineDist {},
        version,
    );
    println!("round trip cosine bytes {} residue {}", bytes, residue);
    assert!(residue > 0, "the fixture must carry descent residue");

    let (l2, l2_store) = build(&sample_vectors(900, 16, 0x78_02), 16, 48, L2Dist {});
    let (bytes, residue) = round_trip(&l2, &l2_store, GraphKind::L2, || L2Dist {}, version);
    println!("round trip l2 bytes {} residue {}", bytes, residue);

    let (l1, l1_store) = build(&sample_vectors(700, 12, 0x78_03), 8, 48, L1Dist {});
    let (bytes, residue) = round_trip(&l1, &l1_store, GraphKind::L1, || L1Dist {}, version);
    println!("round trip l1 bytes {} residue {}", bytes, residue);

    // Ties, where a list holds runs of equal stored distances and only a stable
    // ordering reproduces the file.
    let distinct = sample_vectors(25, 16, 0x78_04);
    let repeated: Vec<Vec<f32>> = (0..600).map(|i| distinct[i % 25].clone()).collect();
    let (ties, ties_store) = build(&repeated, 16, 48, CosineDist {});
    let (bytes, residue) = round_trip(
        &ties,
        &ties_store,
        GraphKind::Cosine,
        || CosineDist {},
        version,
    );
    println!("round trip ties bytes {} residue {}", bytes, residue);

    // The quantized graph, whose elements are `u8` codes.
    const N: usize = 800;
    const DIM: usize = 32;
    const SUBVECTORS: usize = 8;
    let all = crate::test_vectors::clustered(N, DIM, 0x78_05);
    let pq = Arc::new(PQ::new(DIM, SUBVECTORS, 8, 500, None));
    pq.train(&all).unwrap();
    let refs: Vec<&[f32]> = all.iter().map(|v| v.as_slice()).collect();
    let codes = pq.quantize_batch(&refs).unwrap();
    let (quantized, quantized_store) = build(
        &codes,
        16,
        100,
        DistPQ::new(pq.clone(), PqMetric::SquaredL2),
    );
    let (bytes, residue) = round_trip(
        &quantized,
        &quantized_store,
        GraphKind::CosinePq,
        || DistPQ::new(pq.clone(), PqMetric::SquaredL2),
        version,
    );
    println!("round trip quantized bytes {} residue {}", bytes, residue);

    // The scalar quantized graph, whose elements are `i8` codes decoded
    // through the codec's scales on every distance.
    let unit = unit_sample_vectors(900, 24, 0x78_06);
    let codec = Arc::new(Int8Codec::fit(24, &unit).unwrap());
    let dist = Int8Dist::new(codec.clone(), Int8Metric::Cosine);
    let rows: Vec<Vec<i8>> = unit.iter().map(|v| dist.encode(v).unwrap()).collect();
    let (scalar, scalar_store) = build(&rows, 16, 64, dist);
    let (bytes, residue) = round_trip(
        &scalar,
        &scalar_store,
        GraphKind::CosineInt8,
        || Int8Dist::new(codec.clone(), Int8Metric::Cosine),
        version,
    );
    println!("round trip int8 bytes {} residue {}", bytes, residue);
    assert!(residue > 0, "the scalar fixture must carry descent residue");
}

// ============================================================================
// THE SCALAR GRAPH THROUGH THE SEAM
// ============================================================================

/// A scalar quantized graph built through the seam dumps and restores as
/// itself, answers the same page before and after, and the dump is refused
/// by the raw reader on its element and by the wrong space on its kind.
#[test]
fn an_int8_graph_dumps_and_restores_through_the_seam() {
    const N: usize = 1200;
    const DIM: usize = 32;
    let unit = unit_sample_vectors(N, DIM, 0x78_07);
    let codec = Arc::new(Int8Codec::fit(DIM, &unit).unwrap());
    let codes: Vec<Vec<i8>> = unit.iter().map(|v| codec.quantize(v).unwrap()).collect();

    let mut graph = VectorGraph::new_int8("cosine", 16, N, LAYERS, 100, codec.clone());
    assert!(graph.is_int8() && graph.is_quantized() && !graph.is_pq());
    assert!(!graph.holds_raw());
    // The rows the graph stores, being the codes and the norm tail on a
    // cosine graph, encoded through the graph's own codec.
    let rows: Vec<Vec<i8>> = unit.iter().map(|v| graph.int8_encode(v).unwrap()).collect();
    assert!(rows.iter().all(|row| row.len() == DIM + 4));
    // Internal ids from one, as the collection issues them, each record at
    // its place among them, counting from zero. The first record is node
    // zero.
    let batch: Vec<(&[i8], usize, Position)> = rows
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_slice(), i + 1, Position::from_slot(i)))
        .collect();
    graph.insert_batch_int8(&batch).unwrap();
    assert_eq!(graph.nb_points(), N);
    assert_eq!(graph.int8_codes_at(0), Some(codes[0].as_slice()));
    assert_eq!(graph.int8_row_at(0), Some(rows[0].as_slice()));
    assert_eq!(graph.int8_codes_at(N as u32), None);
    assert!(graph.raw_vector_at(0).is_none());
    assert!(graph.codes_at(0).is_none());
    assert_eq!(graph.int8_codec().unwrap().dim(), DIM);
    assert!(graph.open_raw_store(DIM, 1).is_err());
    assert!(graph.push_raw_vector(&unit[0]).is_err());
    assert_eq!(graph.raw_count(), 0);
    assert_eq!(graph.raw_dim(), None);
    assert_eq!(graph.raw_vectors_memory_bytes(), 0);
    assert!(graph.store_memory_bytes() >= N * (DIM + 4));

    let queries = unit_sample_vectors(50, DIM, 0x78_08);
    let admits = |_: &usize| true;
    let before: Vec<Vec<(usize, u32)>> = queries
        .iter()
        .map(|q| {
            graph
                .search(q, 10, 100, Some(&admits))
                .unwrap()
                .into_iter()
                .map(|h| (h.position, h.distance.to_bits()))
                .collect()
        })
        .collect();
    // Every page holds ten, and the nearest record to a stored vector's own
    // decoded twin is that record.
    assert!(before.iter().all(|page| page.len() == 10));
    let twin = codec.reconstruct(&codes[7]).unwrap();
    let norm: f32 = twin.iter().map(|x| x * x).sum::<f32>().sqrt();
    let twin: Vec<f32> = twin.iter().map(|x| x / norm).collect();
    let nearest = graph.search(&twin, 1, 100, Some(&admits)).unwrap();
    assert_eq!(nearest[0].position, 7);

    let dir = tempfile::tempdir().unwrap();
    graph.dump(&FsDir::new(dir.path()), DUMP_FILENAME).unwrap();
    // The mappings hold every record, so each node comes back at the place
    // its id holds among them, which is the position it was built at.
    let held: Vec<u32> = (1..=N as u32).collect();
    let bounds = DumpBounds {
        min_nodes: N,
        max_origin_id: N,
        positions: Some(&held),
        version: 2,
        rows_only: false,
    };

    // The raw reader refuses it on the element, and the wrong space on the
    // kind, each before anything is built.
    let as_raw = restore_graph(
        &FsDir::new(dir.path()),
        DUMP_FILENAME,
        "cosine",
        16,
        100,
        DIM,
        None,
        bounds,
    );
    let reason = as_raw.err().unwrap().detail;
    assert!(
        reason.contains("element type 3") && reason.contains("holds 1"),
        "{reason}"
    );
    let as_l2 = restore_int8_graph(
        &FsDir::new(dir.path()),
        DUMP_FILENAME,
        "l2",
        16,
        100,
        codec.clone(),
        bounds,
    );
    let reason = as_l2.err().unwrap().detail;
    assert!(
        reason.contains("the int8 cosine graph") && reason.contains("declares int8 l2"),
        "{reason}"
    );

    // And it comes back as itself.
    let restored = match restore_int8_graph(
        &FsDir::new(dir.path()),
        DUMP_FILENAME,
        "cosine",
        16,
        100,
        codec.clone(),
        bounds,
    )
    .unwrap()
    {
        Restored::Graph(graph) => *graph,
        Restored::Rows { reason, .. } => panic!("the dump gave its rows alone: {reason}"),
    };
    assert_eq!(restored.nb_points(), N);
    assert!(restored.is_int8());
    let first = (0..N as u32)
        .find(|&node| restored.origin_id_at(node) == 1)
        .expect("the first record has a node");
    assert_eq!(restored.int8_row_at(first), Some(rows[0].as_slice()));
    let after: Vec<Vec<(usize, u32)>> = queries
        .iter()
        .map(|q| {
            restored
                .search(q, 10, 100, Some(&admits))
                .unwrap()
                .into_iter()
                .map(|h| (h.position, h.distance.to_bits()))
                .collect()
        })
        .collect();
    assert_eq!(
        before, after,
        "the restored graph answers the pages the built one answered"
    );

    // Written again, the dump is the same bytes.
    let again = tempfile::tempdir().unwrap();
    restored
        .dump(&FsDir::new(again.path()), DUMP_FILENAME)
        .unwrap();
    assert_eq!(
        std::fs::read(dir.path().join(DUMP_FILENAME)).unwrap(),
        std::fs::read(again.path().join(DUMP_FILENAME)).unwrap()
    );
}

// ============================================================================
// THE NEIGHBOUR LIST SORT
// ============================================================================

/// Two edges at an equal distance keep the order they were filed in.
///
/// **This replaces a comparison against a live `Vec<Arc<_>>` sort, and the
/// reference it held has no meaning now.** The sorts were `sort_unstable`, which
/// dispatches on the element type and orders equal keys differently on the two
/// paths, so reproducing the vendored builder's permutation meant matching the
/// element it sorted as well as the order. That comparison said nothing about
/// what the list ought to hold. It said only that two arbitrary permutations
/// agreed, and it would have gone on agreeing if both were wrong.
///
/// The sorts are stable now, so the permutation over equal keys is a stated
/// property rather than a coincidence of dispatch, and this holds the property.
/// A list carries its entries in the order the reverse update filed them, and
/// ties are common rather than exotic: quantized codes make whole clusters
/// equidistant, and the fixture below ties on purpose.
///
/// The consequence is that a sort no longer depends on the element type, the
/// toolchain's dispatch thresholds, or the width of [`Entry`]. What it does
/// depend on is the comparator being consistent, which `by_distance` is because
/// it panics on the one value that would break it.
#[test]
fn the_entry_sort_keeps_its_insertion_order() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut cases = 0usize;
    let mut tie_bearing = 0usize;
    let mut tied_pairs = 0usize;
    // A layer zero list runs to `2 * m + 1`, which is 33 at the shipped `m` and
    // 129 at the largest `m` the index accepts. Lengths above 20 are the ones
    // that matter most, since that is where the standard library stops running
    // a plain insertion sort and starts merging.
    for len in 1..=130usize {
        for _ in 0..40 {
            // A small number of distinct distances, so ties are the rule.
            let distinct = 1 + (next() % 6) as usize;
            let dists: Vec<f32> = (0..len)
                .map(|_| (next() % distinct as u64) as f32)
                .collect();
            if dists.len() > distinct {
                tie_bearing += 1;
            }

            // `entries_for_test` tags entry `i` with target `i`, so the target
            // is the position it was filed at.
            let mut entries = super::mutable::entries_for_test(&dists);
            super::mutable::sort_entries_for_test(&mut entries);
            assert_eq!(entries.len(), len);

            for pair in entries.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                assert!(
                    a.dist <= b.dist,
                    "the list came out unsorted at length {} on {:?}",
                    len,
                    dists
                );
                if a.dist == b.dist {
                    tied_pairs += 1;
                    assert!(
                        a.target < b.target,
                        "two entries at distance {} came out as {} then {} at \
                         length {}, so the sort reordered a tie",
                        a.dist,
                        a.target,
                        b.target,
                        len
                    );
                }
            }
            cases += 1;
        }
    }
    // The fixture has to reach the property, or this asserts only that the sort
    // sorts. Roughly nine adjacent pairs in ten are tied at these widths.
    assert!(
        tied_pairs > 100_000,
        "only {} tied pairs over {} lists, which is not enough to hold the \
         property",
        tied_pairs,
        cases
    );
    println!(
        "entry sort: {} lists, {} of them holding ties, {} tied adjacent pairs, \
         0 reordered",
        cases, tie_bearing, tied_pairs
    );
}

/// [`Entry`] is eight bytes, which is what keeps the stable sort off the
/// allocator.
///
/// The standard library's stable sort serves its scratch space from a 4 KiB
/// stack buffer whenever the request fits and calls the allocator only above
/// that, so an eight byte element allocates only past 512 entries. The longest
/// list the index can build is `2 * m + 1`, which is 129 at the largest `m`
/// accepted and 33 at the shipped one. A wider `Entry` narrows that margin, and
/// this is where it would be noticed.
#[test]
fn an_entry_is_eight_bytes() {
    assert_eq!(std::mem::size_of::<super::mutable::Entry>(), 8);
    assert_eq!(4096 / std::mem::size_of::<super::mutable::Entry>(), 512);
}

// ============================================================================
// THE LEVEL GENERATOR
// ============================================================================

/// The stream a generator produces, as a checksum over every draw, the first
/// sixty four draws written out, and the redraws it took.
///
/// A checksum rather than the whole sequence because a hundred thousand draws
/// The default scale's stream at `m` 16, over 100,000 draws.
const DEFAULT_STREAM_HASH: u64 = 0x9a98_4bab_5466_7eb7;
#[rustfmt::skip]
const DEFAULT_STREAM_PREFIX: &[u8] = &[
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
];
/// The same at a scale of 4, where the cap binds and the redraw fires.
const CAPPED_STREAM_HASH: u64 = 0x5ea3_633e_ae11_6818;
#[rustfmt::skip]
const CAPPED_STREAM_PREFIX: &[u8] = &[
     0,  1,  2,  1,  2,  0,  1,  0,  2,  4,  1,  1,  3,  5,  8, 14,
     0,  3,  1,  1,  3,  2, 13,  1, 10,  7,  1,  3,  2,  2,  1,  1,
     6,  6,  5,  7,  3,  7,  5,  7,  1,  2,  1,  8,  4,  2,  2,  5,
     8,  0,  0,  3,  2,  0,  0,  4,  1,  5,  0,  0,  0,  0,  0,  0,
];
/// Draws the capped stream sent back for a second value.
const CAPPED_STREAM_REDRAWS: usize = 1_855;
/// A stream reseeded part way through, at a scale of 4 over 5,000 draws.
const RESEEDED_STREAM_HASH: u64 = 0x96f5_f517_51a7_c751;

fn stream_signature(
    scale: f64,
    draws: usize,
    warmup: usize,
    reseed: Option<u64>,
) -> (u64, Vec<u8>, usize) {
    let mut generator = LevelGenerator::new(scale, NB_LAYER_MAX as usize);
    assert_eq!(generator.scale(), scale, "the scale is installed as given");
    for _ in 0..warmup {
        generator.generate();
    }
    if let Some(seed) = reseed {
        generator.set_seed(seed);
    }
    let before = generator.redraws();
    let levels: Vec<u8> = (0..draws).map(|_| generator.generate() as u8).collect();
    // FNV-1a over the draws, which is enough to detect any drift and is written
    // out here so the value does not depend on a hasher the standard library
    // may change.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &level in &levels {
        hash ^= level as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash, levels[..64].to_vec(), generator.redraws() - before)
}

/// The level stream is a particular sequence, and this is that sequence.
///
/// **This replaces a comparison against the vendored generator, and it is
/// stronger on the one hazard that matters.** Both generators drew from
/// `rand::rngs::StdRng`, which `rand` documents as non-portable and free to
/// change algorithm in any release. A comparison between two callers of the
/// same `StdRng` moves with it and stays green while every graph a build
/// produces changes. A recorded stream does not.
///
/// The recording was taken while the generator was `StdRng`, and it is
/// unchanged. `crate::rng::SeededRng` names the algorithm `StdRng` was, so the
/// pin moved no draw and this test is the evidence, since it holds a sequence
/// recorded before the pin existed.
///
/// So a failure here means one of two things now. The draw itself changed, or
/// the scale did. The third cause it used to have, being `rand` replacing
/// `StdRng` underneath the generator, is what the pin removed.
#[test]
fn the_level_stream_matches_the_recorded_one() {
    // The default scale at `m` 16, which is what every shipped index draws
    // with. The cap never binds here: `P(level >= 16)` is `16^-16`.
    let (hash, prefix, redraws) =
        stream_signature(LevelGenerator::default_scale(16), 100_000, 0, None);
    println!(
        "levels default hash {:#018x} redraws {} prefix {:?}",
        hash, redraws, prefix
    );
    assert_eq!(hash, DEFAULT_STREAM_HASH, "the default level stream moved");
    assert_eq!(&prefix[..], DEFAULT_STREAM_PREFIX);
    assert_eq!(redraws, 0, "the cap cannot bind at the default scale");

    // A scale where the cap binds. `P(level >= 16)` is `exp(-16 / 4)`, about
    // one draw in fifty five, so the redraw path is exercised thousands of
    // times and every draw after the first one has to have consumed the same
    // amount of the stream.
    let (hash, prefix, redraws) = stream_signature(4.0, 100_000, 0, None);
    println!(
        "levels capped hash {:#018x} redraws {} prefix {:?}",
        hash, redraws, prefix
    );
    assert_eq!(hash, CAPPED_STREAM_HASH, "the capped level stream moved");
    assert_eq!(&prefix[..], CAPPED_STREAM_PREFIX);
    // The redraw consumes a second value from the same stream, so a generator
    // that redrew at a different rate would diverge from that point on. The
    // count is part of the recorded stream rather than a statistic about it.
    assert_eq!(redraws, CAPPED_STREAM_REDRAWS, "the redraw rate moved");
}

/// `set_seed` resets the stream rather than extending it, whatever it had drawn
/// before.
#[test]
fn the_level_seed_resets_the_generator() {
    // Reseeding to the default after a warm up reproduces the cold stream.
    let cold = stream_signature(LevelGenerator::default_scale(16), 2_000, 0, None);
    let warm = stream_signature(
        LevelGenerator::default_scale(16),
        2_000,
        500,
        Some(DEFAULT_LEVEL_SEED),
    );
    assert_eq!(cold, warm);

    // And a reseed to a chosen value lands on a recorded stream too, with the
    // generator advanced by a different amount first.
    let (hash, _, _) = stream_signature(4.0, 5_000, 137, Some(0x0102_0304_0506_0708));
    println!("levels reseeded hash {:#018x}", hash);
    assert_eq!(hash, RESEEDED_STREAM_HASH, "the reseeded stream moved");
}

/// The creation-time reservation is capped in bytes.
///
/// `Vec::with_capacity` aborts the process on allocation failure rather than
/// unwinding, so the largest declaration `Declaration::validate` admits has to be
/// bounded before it is reached rather than caught afterwards. Checked over the
/// arithmetic rather than by taking the allocation, since taking it is the thing
/// being prevented.
#[test]
fn the_reservation_is_capped_in_bytes() {
    // What `MAX_EXPECTED_SIZE` admits, at the dimension the shipped indexes run
    // at and the degree they run at, whose expected span is 5.
    let declared = 100_000_000usize;
    let per_record = 20 + 1536 * 4 + 33 * 4 + 5 * 4 + (10 + 17 * 4usize).div_ceil(15);
    let reserved = reserved_records::<f32>(1536, 16, 5, declared);
    let uncapped = declared * per_record;
    let capped = reserved * per_record;
    println!(
        "expected_size {} would reserve {} bytes and reserves {} for {} records",
        declared, uncapped, capped, reserved
    );
    assert!(
        uncapped > 500 * (1usize << 30),
        "the uncapped reservation is {} bytes, so there is nothing to cap",
        uncapped
    );
    assert!(reserved < declared);
    assert!(
        capped <= RESERVE_BYTES,
        "the capped reservation is {} bytes against a budget of {}",
        capped,
        RESERVE_BYTES
    );

    // A declaration inside the budget is reserved in full, so the cap bounds
    // the hint rather than replacing it.
    assert_eq!(reserved_records::<f32>(128, 16, 4, 10_000), 10_000);
    assert_eq!(reserved_records::<u8>(96, 16, 5, 50_000), 50_000);
}

/// The raw side store a quantized graph opens goes through the same budget.
///
/// It did not. The declaration reached `VectorStore::with_capacity` directly,
/// so a `quantized_with_raw` index declared at `MAX_EXPECTED_SIZE` and
/// dimension 1,536 asked one allocation for 614 GB. `Vec::with_capacity` aborts
/// the process on failure rather than unwinding, so nothing could turn that
/// into an exception.
#[test]
fn the_raw_side_store_is_capped_in_bytes() {
    let declared = 100_000_000usize;
    let dim = 1536usize;
    let uncapped = declared * dim * 4;
    let reserved = VectorGraph::reserved_raw_records(dim, declared);
    println!(
        "expected_size {} would reserve {} bytes and reserves {} records",
        declared, uncapped, reserved
    );
    assert!(
        uncapped > 500 * (1usize << 30),
        "the uncapped reservation is {} bytes, so there is nothing to cap",
        uncapped
    );
    assert!(reserved < declared);
    assert!(
        reserved * dim * 4 <= RESERVE_BYTES,
        "the capped reservation is {} bytes against a budget of {}",
        reserved * dim * 4,
        RESERVE_BYTES
    );

    // A declaration inside the budget is reserved in full, and a store of any
    // width is reserved for at least one record.
    assert_eq!(VectorGraph::reserved_raw_records(128, 10_000), 10_000);
    assert_eq!(VectorGraph::reserved_raw_records(1536, 20_000), 20_000);
    assert_eq!(VectorGraph::reserved_raw_records(usize::MAX, 5), 1);

    // And the store an opened graph holds really is that size.
    let mut graph = VectorGraph::new_pq(
        "cosine",
        16,
        1_000,
        LAYERS,
        200,
        Arc::new(PQ::new(8, 4, 4, 100, None)),
    );
    let records = VectorGraph::reserved_raw_records(8, declared);
    graph
        .open_raw_store(8, records)
        .expect("a quantized graph accepts a raw side store");
    assert!(graph.holds_raw());
    assert!(
        graph.raw_vectors_memory_bytes() <= RESERVE_BYTES + 1024,
        "the opened store asks for {} bytes",
        graph.raw_vectors_memory_bytes()
    );
    assert_eq!(
        graph.raw_vectors_reserved_bytes(),
        graph.raw_vectors_memory_bytes() - std::mem::size_of::<VectorStore<f32>>(),
        "an empty store has written none of what it asked for"
    );
}

/// What `reserved_memory_mb` reports is what a shrink returns.
///
/// Both are the graph's buffers and its stores priced at the gap between their
/// capacity and their length, so the two are the same arithmetic read at two
/// moments and the accessor can be checked against the operation.
#[test]
fn the_reserved_bytes_are_what_a_shrink_releases() {
    const DIM: usize = 8;
    // A declaration far below what arrives, so the arenas double past it.
    let mut graph = VectorGraph::new_raw("l2", DIM, 8, 64, LAYERS, 100);
    for i in 0..2_000usize {
        let v: Vec<f32> = (0..DIM).map(|d| (i * DIM + d) as f32 * 0.001).collect();
        graph.insert(&v, i, Position::from_slot(i));
    }
    let reserved = graph.links_reserved_bytes() + graph.raw_vectors_reserved_bytes();
    assert!(reserved > 0, "a build past its declaration holds no slack");

    let released = graph.shrink_to_fit();
    assert_eq!(
        released, reserved,
        "the accessor named {} bytes of slack and the shrink released {}",
        reserved, released
    );
    assert_eq!(graph.links_reserved_bytes(), 0);
    assert_eq!(graph.raw_vectors_reserved_bytes(), 0);
    assert_eq!(graph.nb_points(), 2_000);
}

/// The seam's `set_level_seed` reaches the generator its graph draws from.
///
/// Built through the shipped seam rather than through the structure, so what is
/// held is the wiring and not the generator, which the two tests above already
/// hold. Three graphs over the same records: one left at the default, one
/// reseeded to the default, and one reseeded to another value. Compared as the
/// bytes each writes, which is the whole graph and its layer table.
#[test]
fn the_seam_reseeds_the_level_stream() {
    // Unit normalised, because this builds through the seam on the cosine space
    // and `assert_unit_for_cosine` holds every vector that reaches one to what
    // `process_vector_for_space` would have handed it.
    let data = unit_sample_vectors(600, 12, 4242);
    let build = |seed: Option<u64>| {
        let mut graph = VectorGraph::new_raw("cosine", 12, 16, data.len(), LAYERS, 64);
        if let Some(seed) = seed {
            graph.set_level_seed(seed);
        }
        for (id, vector) in data.iter().enumerate() {
            graph.insert(vector, id, Position::from_slot(id));
        }
        let dir = tempfile::tempdir().unwrap();
        graph.dump(&FsDir::new(dir.path()), DUMP_FILENAME).unwrap();
        std::fs::read(dir.path().join(DUMP_FILENAME)).unwrap()
    };

    let untouched = build(None);
    let reseeded_to_default = build(Some(DEFAULT_LEVEL_SEED));
    let reseeded_elsewhere = build(Some(0x0102_0304_0506_0708));

    // A graph nobody reseeded draws from the default, so the setter and the
    // constructor agree.
    assert_eq!(untouched, reseeded_to_default);
    // And the setter is doing the work rather than being a no-op.
    assert_ne!(untouched, reseeded_elsewhere);
    println!(
        "seam reseed: default {} bytes, other seed {} bytes",
        untouched.len(),
        reseeded_elsewhere.len()
    );
}

/// The seam's split insertion is the seam's outright insertion.
///
/// A caller that draws the level, plans at it and installs, which is what the
/// index does across its two guards, builds the graph a caller handing the
/// graph one `insert` at a time builds, byte for byte. The draw sits ahead of
/// the plan rather than inside it, and this holds that moving it moved the
/// stream's consumption nowhere. A third graph installed at the levels the
/// first drew, drawing nothing, is the same graph again, which is what a
/// replay of recorded draws relies on.
#[test]
fn the_split_insertion_is_the_outright_insertion() {
    let data = unit_sample_vectors(600, 12, 4243);
    let dump_of = |graph: &VectorGraph| {
        let dir = tempfile::tempdir().unwrap();
        graph.dump(&FsDir::new(dir.path()), DUMP_FILENAME).unwrap();
        std::fs::read(dir.path().join(DUMP_FILENAME)).unwrap()
    };
    let fresh = || VectorGraph::new_raw("cosine", 12, 16, data.len(), LAYERS, 64);

    let mut outright = fresh();
    let mut split = fresh();
    let mut levels = Vec::with_capacity(data.len());
    for (id, vector) in data.iter().enumerate() {
        outright.insert(vector, id, Position::from_slot(id));
        let level = split.draw_level();
        levels.push(level);
        let planned = split
            .plan_at_level(Record::Raw(vector), level)
            .expect("a raw vector belongs in a raw graph");
        split.install(Record::Raw(vector), id, Position::from_slot(id), planned);
    }
    let outright = dump_of(&outright);
    assert_eq!(outright, dump_of(&split));

    let mut replayed = fresh();
    for ((id, vector), &level) in data.iter().enumerate().zip(&levels) {
        let planned = replayed
            .plan_at_level(Record::Raw(vector), level)
            .expect("a raw vector belongs in a raw graph");
        replayed.install(Record::Raw(vector), id, Position::from_slot(id), planned);
    }
    assert_eq!(outright, dump_of(&replayed));
    assert!(
        levels.iter().any(|&level| level > 0),
        "the sample drew above the base layer, so the levels did some work"
    );
}

/// The graph the loader's collection starts from asks the allocator for
/// nothing, and given the declared reservation afterwards it holds what one
/// built with the reservation holds, buffer for buffer, and builds the same
/// graph from the same records.
///
/// Through the seam, which is what the loader calls. One declaration the
/// budget reserves in full and one it caps.
#[test]
fn a_graph_reserved_after_it_is_built_holds_what_new_reserves() {
    fn arrays(graph: &VectorGraph) -> (super::mutable::GraphArrays, usize, usize) {
        match graph {
            VectorGraph::L2(b) => (
                b.graph.arrays(),
                b.store.memory_bytes(),
                b.store.reserved_bytes(),
            ),
            _ => unreachable!("the graphs here are l2 graphs"),
        }
    }

    for (dim, m, declared) in [(8usize, 4usize, 5_000usize), (64, 32, 1_000_000)] {
        let unreserved = VectorGraph::new_raw_unreserved("l2", dim, m, declared, LAYERS, 64);
        let (shape, store_bytes, store_reserved) = arrays(&unreserved);
        assert!(
            shape.buffers.iter().all(|(_, capacity, _)| *capacity == 0),
            "{:?}",
            shape.buffers
        );
        assert_eq!(store_bytes, std::mem::size_of::<VectorStore<f32>>());
        assert_eq!(store_reserved, 0);
        assert_eq!(unreserved.links_reserved_bytes(), 0);

        let mut later = VectorGraph::new_raw_unreserved("l2", dim, m, declared, LAYERS, 64);
        later.reserve_declared(declared);
        let mut built = VectorGraph::new_raw("l2", dim, m, declared, LAYERS, 64);
        assert!(built.links_reserved_bytes() > 0);
        assert_eq!(
            arrays(&later),
            arrays(&built),
            "dim {} declared {}",
            dim,
            declared
        );
        assert_eq!(later.links_memory_bytes(), built.links_memory_bytes());

        for id in 0..300usize {
            let vector: Vec<f32> = (0..dim)
                .map(|d| ((id * 31 + d * 7) % 97) as f32 * 0.01)
                .collect();
            later.insert(&vector, id + 1, Position::from_slot(id + 1));
            built.insert(&vector, id + 1, Position::from_slot(id + 1));
        }
        assert_eq!(
            arrays(&later),
            arrays(&built),
            "dim {} declared {}",
            dim,
            declared
        );
    }
}

// ============================================================================
// THE STOP RULE AND THE TWIN
// ============================================================================

/// The node a graph built by [`build`] gave the point inserted as `id`.
fn node_of_id<T, D>(graph: &MutableGraph<T, D>, id: usize) -> u32
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
{
    (0..graph.nb_points() as u32)
        .find(|&node| graph.origin_id_of(node) == id)
        .expect("every inserted id has a node")
}

/// Whether every node reaches every other through the base layer's lists,
/// which holds where a walk over the lists and a walk over them backwards
/// from one node each reach every node.
fn base_layer_strongly_connected<T, D>(graph: &MutableGraph<T, D>) -> bool
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
{
    let n = graph.nb_points();
    let mut backward: Vec<Vec<u32>> = vec![Vec::new(); n];
    for node in 0..n as u32 {
        for &target in graph.neighbours_at(node, 0) {
            backward[target as usize].push(node);
        }
    }
    let reaches_all = |next: &dyn Fn(u32) -> Vec<u32>| {
        let mut seen = vec![false; n];
        let mut stack = vec![0u32];
        seen[0] = true;
        while let Some(node) = stack.pop() {
            for target in next(node) {
                if !seen[target as usize] {
                    seen[target as usize] = true;
                    stack.push(target);
                }
            }
        }
        seen.iter().all(|&s| s)
    };
    reaches_all(&|node| graph.neighbours_at(node, 0).to_vec())
        && reaches_all(&|node| backward[node as usize].clone())
}

/// A traversal under a predicate admitting fewer points than its width
/// reaches every admitted point the base layer connects to its start, and
/// returns the nearest `knbn` of them at every width at or above the
/// admitted count. At a width below it the page is still `knbn` long.
///
/// One point in fifty is admitted, and each query is an admitted point's own
/// vector, so the first point admitted lies at distance zero and every
/// candidate after it lies farther. The page holds the ten admitted points an
/// exact scan ranks first, positions and score bits both, and asked for all
/// twenty at each width at or above twenty, every admitted point in the
/// scan's order.
///
/// A second graph, built at `m` 2 and `ef_construction` 16 over clustered
/// points in two dimensions with one point in twenty admitted, is asked for
/// ten at widths of forty and four hundred from every point not admitted.
/// Many of those traversals hold ten admitted points before they reach one
/// of the nearest ten, so the page is the scan's only where the traversal
/// goes on until its heap holds the width.
#[test]
fn a_traversal_under_a_sparse_predicate_returns_the_nearest_admitted_points() {
    let data = sample_vectors(1_000, 8, 0x0223);
    let (graph, store) = build(&data, 16, 64, L2Dist {});
    assert!(
        base_layer_strongly_connected(&graph),
        "every admitted point is reachable from any start"
    );
    let admits = |id: &usize| id % 50 == 3;
    let admitted: Vec<usize> = (0..data.len()).filter(admits).collect();
    assert_eq!(admitted.len(), 20);
    for &at in &admitted {
        let query = &data[at];
        for ef in [20, 40, 400] {
            assert_eq!(
                admitted_page(&graph, &store, query, 10, ef, &admits),
                nearest_admitted(&data, &admitted, query, 10),
                "query {at} at width {ef}"
            );
            assert_eq!(
                admitted_page(&graph, &store, query, 20, ef, &admits),
                nearest_admitted(&data, &admitted, query, 20),
                "query {at} at width {ef}, every admitted point"
            );
        }
        let page = graph.search(&store, query, 10, 10, Some(&admits));
        assert_eq!(page.len(), 10, "query {at} at width 10");
        assert!(page.iter().all(|hit| admits(&hit.position)));
    }

    let sparse = crate::test_vectors::clustered(400, 2, 0x0223);
    let (graph, store) = build(&sparse, 2, 16, L2Dist {});
    assert!(
        base_layer_strongly_connected(&graph),
        "every admitted point of the sparse graph is reachable from any start"
    );
    let admits = |id: &usize| id % 20 == 3;
    let admitted: Vec<usize> = (0..sparse.len()).filter(admits).collect();
    assert_eq!(admitted.len(), 20);
    for at in (0..sparse.len()).filter(|id| !admits(id)) {
        let query = &sparse[at];
        for ef in [40, 400] {
            assert_eq!(
                admitted_page(&graph, &store, query, 10, ef, &admits),
                nearest_admitted(&sparse, &admitted, query, 10),
                "sparse graph, query {at} at width {ef}"
            );
        }
    }
}

/// The `n` points of `admitted` nearest `query` under the l2 kernel, by
/// distance and then by id, as ids and score bits.
fn nearest_admitted(
    data: &[Vec<f32>],
    admitted: &[usize],
    query: &[f32],
    n: usize,
) -> Vec<(usize, u32)> {
    let mut ranked: Vec<(f32, usize)> = admitted
        .iter()
        .map(|&id| (L2Dist {}.eval(query, &data[id]), id))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked[..n]
        .iter()
        .map(|&(distance, id)| (id, distance.to_bits()))
        .collect()
}

/// The page a traversal of `graph` under `admits` returns, as ids and score
/// bits.
fn admitted_page<D>(
    graph: &MutableGraph<f32, D>,
    store: &VectorStore<f32>,
    query: &[f32],
    n: usize,
    ef: usize,
    admits: &impl Fn(&usize) -> bool,
) -> Vec<(usize, u32)>
where
    D: Distance<f32> + Send + Sync,
{
    graph
        .search(store, query, n, ef, Some(admits))
        .iter()
        .map(|hit| (hit.position, hit.distance.to_bits()))
        .collect()
}

/// With no predicate the size test ends no traversal: a graph searched
/// with a predicate admitting every point returns the page the search with
/// none returns, at widths below, at and above the point count.
///
/// The sparse graph of the stop rule's test, built at `m` 2 over clustered
/// points in two dimensions, is searched the same two ways from every point
/// at widths of ten and forty, and the two pages agree there as well. Its
/// searches with no predicate end before they visit every node, so a
/// traversal under the predicate that went on past its distance test would
/// return pages they do not.
#[test]
fn a_predicate_admitting_every_point_returns_the_unfiltered_page() {
    let data = sample_vectors(300, 8, 0x0227);
    let (graph, store) = build(&data, 8, 32, L2Dist {});
    let every = |_: &usize| true;
    for q in [0usize, 77, 299] {
        for ef in [1, 10, 300, 600] {
            let bare = graph.search(&store, &data[q], 10, ef, None::<&BoxedFilter>);
            let admitted = graph.search(&store, &data[q], 10, ef, Some(&every));
            let bits = |page: &[super::GraphHit]| -> Vec<(usize, u32)> {
                page.iter()
                    .map(|hit| (hit.position, hit.distance.to_bits()))
                    .collect()
            };
            assert_eq!(bits(&bare), bits(&admitted), "query {q} at width {ef}");
        }
    }

    let sparse = crate::test_vectors::clustered(400, 2, 0x0223);
    let (graph, store) = build(&sparse, 2, 16, L2Dist {});
    let bits = |page: &[super::GraphHit]| -> Vec<(usize, u32)> {
        page.iter()
            .map(|hit| (hit.position, hit.distance.to_bits()))
            .collect()
    };
    for (q, query) in sparse.iter().enumerate() {
        for ef in [10, 40] {
            let bare = graph.search(&store, query, 10, ef, None::<&BoxedFilter>);
            let admitted = graph.search(&store, query, 10, ef, Some(&every));
            assert_eq!(
                bits(&bare),
                bits(&admitted),
                "sparse graph, query {q} at width {ef}"
            );
        }
    }
}

/// A point inserted with the row of a point already held keeps that twin
/// and the neighbours the rule selects from the candidates after it.
///
/// The twin is the first candidate the selection pops, at distance zero, and
/// every other candidate is exactly as far from it as from the new point.
/// The new point's base list holds the twin and more, within its budget of
/// `2 * m`, and among the rest no neighbour lies closer to an earlier one in
/// the list than to the new point, which is the rule with the twin left out.
#[test]
fn a_twin_keeps_the_neighbours_the_rule_selects_past_it() {
    for m in [2usize, 8] {
        let mut data = sample_vectors(400, 8, 0x0224);
        let original = 123;
        data.push(data[original].clone());
        let (graph, store) = build(&data, m, 64, L2Dist {});
        let twin = node_of_id(&graph, 400);
        let original_node = node_of_id(&graph, original);
        let list = graph.neighbours_at(twin, 0);
        assert!(
            list.contains(&original_node),
            "m {m}: the twin keeps the point it copies"
        );
        assert!(
            list.len() > 1,
            "m {m}: the twin holds a list of {} where the rule selects past its copy",
            list.len()
        );
        assert!(
            list.len() <= 2 * m,
            "m {m}: the twin holds a list of {} over its budget of {}",
            list.len(),
            2 * m
        );
        let rest: Vec<u32> = list
            .iter()
            .copied()
            .filter(|&node| node != original_node)
            .collect();
        let dist = L2Dist {};
        for (k, &e) in rest.iter().enumerate() {
            let to_new = dist.eval(&data[400], store.get(e));
            for &r in &rest[..k] {
                assert!(
                    dist.eval(store.get(e), store.get(r)) >= to_new,
                    "m {m}: node {e} is kept behind node {r}, which prunes it"
                );
            }
        }
    }
}

/// What the base list of the last point of `data` breaks of the rule, where
/// the point at `head` is the candidate its selection pops first: the head
/// missing from the list, a list of one, a list over its budget of `2 * m`,
/// or a kept neighbour that an earlier one in the list prunes, being closer
/// to it than the new point is. Each fault is named with `label`.
///
/// Holds first that `head` lies nearer the new point than every other point
/// does, and that every other point lies exactly as far from `head` as from
/// the new point, bit for bit, so the case reaches the tie it is named for.
fn faults_past_the_head<T, D>(
    label: &str,
    data: &[Vec<T>],
    head: usize,
    m: usize,
    dist: impl Fn() -> D,
) -> Vec<String>
where
    T: Clone + Send + Sync + PartialEq,
    D: Distance<T> + Send + Sync,
{
    let new = data.len() - 1;
    let kernel = dist();
    let to_head = kernel.eval(&data[new], &data[head]);
    for (at, row) in data[..new].iter().enumerate() {
        if at == head {
            continue;
        }
        assert!(
            to_head < kernel.eval(&data[new], row),
            "{label}: point {at} lies no farther from the new point than the head"
        );
        assert_eq!(
            kernel.eval(row, &data[head]).to_bits(),
            kernel.eval(row, &data[new]).to_bits(),
            "{label}: point {at} does not tie the head with the new point"
        );
    }
    let (graph, store) = build(data, m, 64, dist());
    let node = node_of_id(&graph, new);
    let head_node = node_of_id(&graph, head);
    let list = graph.neighbours_at(node, 0);
    let mut faults = Vec::new();
    if !list.contains(&head_node) {
        faults.push(format!("{label}: the list does not hold the head"));
    }
    if list.len() < 2 {
        faults.push(format!(
            "{label}: a list of {} where the rule selects past the head",
            list.len()
        ));
    }
    if list.len() > 2 * m {
        faults.push(format!(
            "{label}: a list of {} over its budget of {}",
            list.len(),
            2 * m
        ));
    }
    let rest: Vec<u32> = list.iter().copied().filter(|&n| n != head_node).collect();
    for (k, &e) in rest.iter().enumerate() {
        let to_new = kernel.eval(&data[new], store.get(e));
        for &r in &rest[..k] {
            if kernel.eval(store.get(e), store.get(r)) < to_new {
                faults.push(format!(
                    "{label}: node {e} is kept behind node {r}, which prunes it"
                ));
            }
        }
    }
    faults
}

/// Every graph kind on every metric it serves keeps a full list past a head
/// that ties with the new point against every other point.
///
/// The head is the candidate the selection pops first, and each case makes it
/// tie with the new point bit for bit against every other point the graph
/// holds. On every raw, product quantized and scalar graph the head holds the
/// new point's row, the quantized rows coming from two different raw rows
/// with equal codes, and a cosine graph holding rows of lengths other than
/// one is among them. On the scalar cosine graph of width 5 fitted where four
/// dimensions hold zeros, the head's codes are the new point's halved. On
/// every raw and scalar metric, the head differs from the new point only in
/// the sign of a dimension every other point holds at zero, and on the raw
/// l2 graph only in the last place of such a dimension. The new point's base
/// list holds the head and more, within its budget, and no neighbour in it
/// lies closer to an earlier one than to the new point. A group of copies of
/// one row leaves the last copy one copy and the rest from the rule. Every
/// case is checked and every fault named before the test fails.
#[test]
fn a_twin_keeps_its_neighbours_on_every_graph_kind() {
    const M: usize = 8;
    const N: usize = 400;
    const HEAD: usize = 123;
    let mut faults = Vec::new();
    let with_copy = |rows: &[Vec<f32>]| -> Vec<Vec<f32>> {
        let mut data = rows.to_vec();
        data.push(rows[HEAD].clone());
        data
    };

    // Raw rows, each metric over a row equal to the head's. A cosine graph
    // scores the rows it is given, so one holds rows of lengths from a half to
    // eight tenths with the head the longest, at nine tenths. Under the inner
    // product the head is three times its length, so it is the nearest.
    let plain = sample_vectors(N, 8, 0x0229);
    let unit = unit_sample_vectors(N, 8, 0x022b);
    let scaled: Vec<Vec<f32>> = unit
        .iter()
        .enumerate()
        .map(|(at, v)| {
            let length = if at == HEAD {
                0.9
            } else {
                0.5 + 0.05 * (at % 7) as f32
            };
            v.iter().map(|x| x * length).collect()
        })
        .collect();
    let mut long = plain.clone();
    long[HEAD] = long[HEAD].iter().map(|x| x * 3.0).collect();
    faults.extend(faults_past_the_head(
        "raw l2, an equal row",
        &with_copy(&plain),
        HEAD,
        M,
        || L2Dist {},
    ));
    faults.extend(faults_past_the_head(
        "raw l1, an equal row",
        &with_copy(&plain),
        HEAD,
        M,
        || L1Dist {},
    ));
    faults.extend(faults_past_the_head(
        "raw dot, an equal row",
        &with_copy(&long),
        HEAD,
        M,
        || DotDist {},
    ));
    faults.extend(faults_past_the_head(
        "raw cosine, an equal row",
        &with_copy(&unit),
        HEAD,
        M,
        || CosineDist {},
    ));
    faults.extend(faults_past_the_head(
        "raw cosine, an equal row of length nine tenths",
        &with_copy(&scaled),
        HEAD,
        M,
        || CosineDist {},
    ));

    // Two different raw rows with equal product quantized codes, on each
    // quantized graph, the l1 graph scored by the squared distance as it is.
    let equal_codes = |pq: &PQ, rows: &[Vec<f32>]| -> Vec<Vec<u8>> {
        let mut near = rows[HEAD].clone();
        near[0] += 1.0e-4;
        let mut codes: Vec<Vec<u8>> = rows.iter().map(|v| pq.quantize(v).unwrap()).collect();
        let near_codes = pq.quantize(&near).unwrap();
        assert_ne!(near, rows[HEAD]);
        assert_eq!(near_codes, codes[HEAD], "the two raw rows quantize alike");
        codes.push(near_codes);
        codes
    };
    let pq_plain = Arc::new(PQ::new(8, 4, 4, N, None));
    pq_plain.train(&plain).unwrap();
    let plain_codes = equal_codes(&pq_plain, &plain);
    faults.extend(faults_past_the_head(
        "product quantized l2, two raw rows with equal codes",
        &plain_codes,
        HEAD,
        M,
        || DistPQ::new(pq_plain.clone(), PqMetric::SquaredL2),
    ));
    faults.extend(faults_past_the_head(
        "product quantized l1, two raw rows with equal codes",
        &plain_codes,
        HEAD,
        M,
        || DistPQ::new(pq_plain.clone(), PqMetric::SquaredL2),
    ));
    let pq_unit = Arc::new(PQ::new(8, 4, 4, N, None));
    pq_unit.train(&unit).unwrap();
    faults.extend(faults_past_the_head(
        "product quantized cosine, two raw rows with equal codes",
        &equal_codes(&pq_unit, &unit),
        HEAD,
        M,
        || DistPQ::new(pq_unit.clone(), PqMetric::Cosine),
    ));

    // Two different raw rows with equal scalar codes, on each scalar graph.
    for (label, metric, rows) in [
        (
            "scalar l2, two raw rows with equal codes",
            Int8Metric::L2,
            &plain,
        ),
        (
            "scalar l1, two raw rows with equal codes",
            Int8Metric::L1,
            &plain,
        ),
        (
            "scalar dot, two raw rows with equal codes",
            Int8Metric::Dot,
            &long,
        ),
        (
            "scalar cosine, two raw rows with equal codes",
            Int8Metric::Cosine,
            &unit,
        ),
    ] {
        let codec = Arc::new(Int8Codec::fit(8, rows).unwrap());
        let kernel = Int8Dist::new(codec.clone(), metric);
        let mut coded: Vec<Vec<i8>> = rows.iter().map(|v| kernel.encode(v).unwrap()).collect();
        let mut near = rows[HEAD].clone();
        near[0] += 1.0e-5;
        let near_row = kernel.encode(&near).unwrap();
        assert_ne!(near, rows[HEAD]);
        assert_eq!(
            near_row, coded[HEAD],
            "{label}: the two raw rows encode alike"
        );
        coded.push(near_row);
        faults.extend(faults_past_the_head(label, &coded, HEAD, M, || {
            Int8Dist::new(codec.clone(), metric)
        }));
    }

    // On the scalar cosine graph of width 5 fitted where dimensions 0 to 3
    // hold zeros, the head's codes are the new point's halved. Every other
    // row holds one to three of the first four dimensions at one or minus
    // one, so its codes there are not zero.
    let fitted = Arc::new(Int8Codec::fit(5, &[vec![0.0, 0.0, 0.0, 0.0, 1.0]]).unwrap());
    let cosine5 = Int8Dist::new(fitted.clone(), Int8Metric::Cosine);
    let mut rows5: Vec<Vec<i8>> = sample_vectors(N, 5, 0x022d)
        .iter()
        .enumerate()
        .map(|(at, s)| {
            let mut v: Vec<f32> = s[..4]
                .iter()
                .map(|&x| {
                    if x > 0.15 {
                        1.0
                    } else if x < -0.15 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let held = v.iter().filter(|&&x| x != 0.0).count();
            if held == 0 {
                v[at % 4] = 1.0;
            } else if held == 4 {
                v[at % 4] = 0.0;
            }
            v.push(s[4] * 1.8);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let unit: Vec<f32> = v.iter().map(|x| x / norm).collect();
            cosine5.encode(&unit).unwrap()
        })
        .collect();
    let head5 = cosine5
        .encode(&[0.47697, 0.47697, 0.47697, 0.47697, 0.3])
        .unwrap();
    let new5 = cosine5.encode(&[0.4, 0.4, 0.4, 0.4, 0.6]).unwrap();
    assert_eq!(cosine5.codes_of_row(&head5), &[0, 0, 0, 0, 38]);
    assert_eq!(cosine5.codes_of_row(&new5), &[0, 0, 0, 0, 76]);
    rows5.push(head5);
    rows5.push(new5);
    faults.extend(faults_past_the_head(
        "scalar cosine of width 5, codes in a power-of-two ratio",
        &rows5,
        N,
        M,
        || Int8Dist::new(fitted.clone(), Int8Metric::Cosine),
    ));

    // On every raw and scalar metric, the head differs from the new point
    // only in the sign of dimension 7, which every other point holds at
    // zero. The pair lies about a point none of the others holds, at three
    // times its length under the inner product.
    let flat: Vec<Vec<f32>> = sample_vectors(N, 8, 0x022f)
        .into_iter()
        .map(|mut v| {
            v[7] = 0.0;
            v
        })
        .collect();
    let centre = sample_vectors(1, 8, 0x0231)[0].clone();
    let pair = |rows: &[Vec<f32>], centre: &[f32], a: f32| -> Vec<Vec<f32>> {
        let mut data = rows.to_vec();
        for sign in [1.0f32, -1.0] {
            let mut v = centre.to_vec();
            v[7] = sign * a;
            data.push(v);
        }
        data
    };
    let unit_rows = |rows: Vec<Vec<f32>>| -> Vec<Vec<f32>> {
        rows.into_iter()
            .map(|v| {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter().map(|x| x / norm).collect()
            })
            .collect()
    };
    let long_centre: Vec<f32> = centre.iter().map(|x| x * 3.0).collect();
    let signs = pair(&flat, &centre, 0.01);
    let unit_signs = unit_rows(signs.clone());
    let long_signs = pair(&flat, &long_centre, 0.01);
    faults.extend(faults_past_the_head(
        "raw l2, rows differing in one sign",
        &signs,
        N,
        M,
        || L2Dist {},
    ));
    faults.extend(faults_past_the_head(
        "raw l1, rows differing in one sign",
        &signs,
        N,
        M,
        || L1Dist {},
    ));
    faults.extend(faults_past_the_head(
        "raw dot, rows differing in one sign",
        &long_signs,
        N,
        M,
        || DotDist {},
    ));
    faults.extend(faults_past_the_head(
        "raw cosine, rows differing in one sign",
        &unit_signs,
        N,
        M,
        || CosineDist {},
    ));
    for (label, metric, rows) in [
        (
            "scalar l2, rows differing in one sign",
            Int8Metric::L2,
            &signs,
        ),
        (
            "scalar l1, rows differing in one sign",
            Int8Metric::L1,
            &signs,
        ),
        (
            "scalar dot, rows differing in one sign",
            Int8Metric::Dot,
            &long_signs,
        ),
        (
            "scalar cosine, rows differing in one sign",
            Int8Metric::Cosine,
            &unit_signs,
        ),
    ] {
        let codec = Arc::new(Int8Codec::fit(8, rows).unwrap());
        let kernel = Int8Dist::new(codec.clone(), metric);
        let coded: Vec<Vec<i8>> = rows.iter().map(|v| kernel.encode(v).unwrap()).collect();
        faults.extend(faults_past_the_head(label, &coded, N, M, || {
            Int8Dist::new(codec.clone(), metric)
        }));
    }

    // On the raw l2 graph, the head differs from the new point only in the
    // last place of dimension 7, which every other point holds at zero.
    let a = 1.0e-6f32;
    let mut last_place = flat.clone();
    let mut head_row = centre.clone();
    head_row[7] = a;
    let mut new_row = centre.clone();
    new_row[7] = f32::from_bits(a.to_bits() + 1);
    last_place.push(head_row);
    last_place.push(new_row);
    faults.extend(faults_past_the_head(
        "raw l2, rows differing in the last place of one value",
        &last_place,
        N,
        M,
        || L2Dist {},
    ));

    // Copies of one row fill no list: the last of 3 m copies keeps one copy
    // and the neighbours the rule selects past them.
    let row = sample_vectors(1, 8, 0x0233)[0].clone();
    let mut copies = plain.clone();
    copies.extend((0..3 * M).map(|_| row.clone()));
    let (graph, _) = build(&copies, M, 64, L2Dist {});
    let list = graph.neighbours_at(node_of_id(&graph, copies.len() - 1), 0);
    let held = list
        .iter()
        .filter(|&&node| graph.origin_id_of(node) >= N)
        .count();
    if held != 1 || list.len() < 2 {
        faults.push(format!(
            "raw l2, {} copies of one row: the last keeps {held} copies in a list of {}",
            3 * M,
            list.len()
        ));
    }

    assert!(
        faults.is_empty(),
        "{} faults:\n{}",
        faults.len(),
        faults.join("\n")
    );
}

// ============================================================================
// THE STRUCTURE UNDER RANDOM WRITES
// ============================================================================

/// The insertions each graph kind takes, unless `ZEUSDB_FUZZ_CASES` sets
/// another number for a deep run.
fn structure_insertions() -> usize {
    std::env::var("ZEUSDB_FUZZ_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300)
}

/// The nodes up to which the structure is asked after every step. Past it,
/// every 64th step asks it, and the last step always does.
const ASKED_EVERY_STEP: usize = 1_000;

/// One graph kind as the structure test builds it, with the quantizer a
/// quantized kind encodes through.
enum StructureKind {
    Raw(&'static str),
    Pq(&'static str, Arc<PQ>),
    Int8(&'static str, Arc<Int8Codec>),
}

impl StructureKind {
    fn label(&self) -> String {
        match self {
            StructureKind::Raw(space) => format!("raw {space}"),
            StructureKind::Pq(space, _) => format!("product quantized {space}"),
            StructureKind::Int8(space, _) => format!("scalar quantized {space}"),
        }
    }

    fn space(&self) -> &'static str {
        match self {
            StructureKind::Raw(space)
            | StructureKind::Pq(space, _)
            | StructureKind::Int8(space, _) => space,
        }
    }

    /// An empty graph of this kind at degree `m`, its levels drawn from
    /// `seed`.
    fn empty(&self, m: usize, seed: u64) -> VectorGraph {
        let mut graph = match self {
            StructureKind::Raw(space) => VectorGraph::new_raw(space, 8, m, 64, LAYERS, 40),
            StructureKind::Pq(space, pq) => {
                VectorGraph::new_pq(space, m, 64, LAYERS, 40, pq.clone())
            }
            StructureKind::Int8(space, codec) => {
                VectorGraph::new_int8(space, m, 64, LAYERS, 40, codec.clone())
            }
        };
        graph.set_level_seed(seed);
        graph
    }
}

/// One record as the structure test holds it: its vector, as the space
/// stores it, and the node the graph holds it at.
struct Placed {
    vector: Vec<f32>,
    node: u32,
}

/// Insert `vector` as record `id` at position `id`, encoded as the kind
/// encodes it, and hand back the node it took.
fn place(graph: &mut VectorGraph, kind: &StructureKind, vector: &[f32], id: usize) -> u32 {
    let node = u32::try_from(graph.nb_points()).unwrap();
    let at = Position::from_slot(id);
    match kind {
        StructureKind::Raw(_) => graph.insert(vector, id, at),
        StructureKind::Pq(_, pq) => {
            let codes = pq.quantize(vector).unwrap();
            graph.insert_batch_pq(&[(&codes, id, at)]).unwrap();
        }
        StructureKind::Int8(..) => {
            let row = graph.int8_encode(vector).unwrap();
            graph.insert_batch_int8(&[(&row, id, at)]).unwrap();
        }
    }
    node
}

/// Every kind's graph holds its own structure through a seeded sequence of
/// insertions, overwrites, strandings and rebuilds, asked after every step
/// while the graph holds up to a thousand nodes and every 64th step past
/// that. An overwrite files the record at a new node and strands the old
/// one, a stranding clears a node's record, and a rebuild inserts every
/// held record into a new graph in the order of its old node, at a degree
/// drawn afresh, as a compaction and a rebuild do. A rebuild waits until as
/// many records have been inserted since the last one as the graph holds,
/// so the rebuilds cost no more than the insertions, and one runs once half
/// the insertions are in where none has yet. The kinds are raw
/// under the four metrics, product quantized under cosine and `l2`, which
/// are the spaces it takes, and scalar quantized under the four metrics.
#[test]
fn every_graph_kind_holds_its_structure_under_random_writes() {
    let budget = structure_insertions();
    let sample = sample_vectors(1_000, 8, 0x0224_5eed);
    let units = unit_sample_vectors(1_000, 8, 0x0224_5eed);
    let trained = |space: &str| {
        let pq = Arc::new(PQ::new(8, 4, 4, 1_000, None));
        pq.train(if space == "cosine" { &units } else { &sample })
            .unwrap();
        pq
    };
    let fitted = |space: &str| {
        Arc::new(Int8Codec::fit(8, if space == "cosine" { &units } else { &sample }).unwrap())
    };
    let mut kinds: Vec<StructureKind> = ["cosine", "l2", "l1", "dot"]
        .into_iter()
        .map(StructureKind::Raw)
        .collect();
    kinds.extend(
        ["cosine", "l2"]
            .into_iter()
            .map(|space| StructureKind::Pq(space, trained(space))),
    );
    kinds.extend(
        ["cosine", "l2", "l1", "dot"]
            .into_iter()
            .map(|space| StructureKind::Int8(space, fitted(space))),
    );
    for (k, kind) in kinds.iter().enumerate() {
        let label = kind.label();
        let mut state = 0x0224_0000_5eed_0001u64 ^ ((k as u64) << 40);
        let mut draw = move |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound.max(1) as u64) as usize
        };
        let vector = |draw: &mut dyn FnMut(usize) -> usize| -> Vec<f32> {
            let raw: Vec<f32> = (0..8).map(|_| (draw(41) as f32 - 20.0) * 0.25).collect();
            let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
            if kind.space() == "cosine" && norm > 0.0 {
                raw.iter().map(|x| x / norm).collect()
            } else {
                raw
            }
        };
        let mut graph = kind.empty(4 + draw(5), 0x0224 + k as u64);
        let mut held: BTreeMap<usize, Placed> = BTreeMap::new();
        let (mut inserted, mut since_rebuild, mut next_id) = (0usize, 0usize, 0usize);
        let (mut step, mut rebuilds, mut stranded) = (0usize, 0usize, 0usize);
        while inserted < budget {
            step += 1;
            let roll = if rebuilds == 0 && inserted >= budget / 2 {
                99
            } else {
                draw(100)
            };
            if roll < 70 || held.is_empty() {
                for _ in 0..1 + draw(8) {
                    let v = vector(&mut draw);
                    let node = place(&mut graph, kind, &v, next_id);
                    held.insert(next_id, Placed { vector: v, node });
                    next_id += 1;
                    inserted += 1;
                    since_rebuild += 1;
                }
            } else if roll < 85 {
                for _ in 0..1 + draw(4) {
                    let id = *held.keys().nth(draw(held.len())).unwrap();
                    let old = held[&id].node;
                    graph.records_mut()[old as usize] = Position::NONE;
                    stranded += 1;
                    let v = vector(&mut draw);
                    let node = place(&mut graph, kind, &v, id);
                    held.insert(id, Placed { vector: v, node });
                    inserted += 1;
                    since_rebuild += 1;
                }
            } else if roll < 97 {
                for _ in 0..1 + draw(4) {
                    if held.is_empty() {
                        break;
                    }
                    let id = *held.keys().nth(draw(held.len())).unwrap();
                    let gone = held.remove(&id).unwrap();
                    graph.records_mut()[gone.node as usize] = Position::NONE;
                    stranded += 1;
                }
            } else if since_rebuild >= held.len() {
                let mut order: Vec<(u32, usize)> =
                    held.iter().map(|(&id, placed)| (placed.node, id)).collect();
                order.sort_unstable();
                graph = kind.empty(4 + draw(5), 0x0224 + k as u64 + rebuilds as u64);
                for (_, id) in order {
                    let v = held[&id].vector.clone();
                    let node = place(&mut graph, kind, &v, id);
                    held.get_mut(&id).unwrap().node = node;
                }
                since_rebuild = 0;
                rebuilds += 1;
            }
            let last = inserted >= budget;
            if graph.nb_points() <= ASKED_EVERY_STEP || step % 64 == 0 || last {
                if let Err(broken) = graph.structure_holds() {
                    panic!(
                        "{label}, step {step}, {} nodes: {broken}",
                        graph.nb_points()
                    );
                }
            }
        }
        assert!(
            rebuilds > 0 && stranded > 0,
            "{label}: the sequence rebuilt {rebuilds} times and stranded {stranded} nodes"
        );
    }
}
