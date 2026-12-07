//! The traversal, over whatever structure holds the topology.
//!
//! Written against an accessor rather than against a layout.
//! [`super::mutable::MutableGraph`], whose fixed-capacity slabs are the shape
//! construction needs, is what the accessor reads, through `Bound` for a
//! search and `Pending` for an insertion.

use super::dump::NB_LAYER_MAX;
use super::{Distance, GraphHit};
use crate::distance::farthest_if_nan;
use std::collections::BinaryHeap;

/// Layers every graph carries, the fixed count [`NB_LAYER_MAX`].
pub(super) const LAYERS: usize = NB_LAYER_MAX as usize;

/// What the traversal needs of a graph, and nothing more.
///
/// A node is a `u32` index into whatever arena the implementor holds. The
/// traversal never learns how a neighbour list is stored, only that asking for
/// one by node and layer hands back a slice of node indices in the graph's own
/// order.
pub(super) trait Topology {
    /// The element type stored vectors hold.
    type Elem: Send + Sync;
    /// What evaluates the distance between a query and a stored vector,
    /// being the scorer of the path the traversal runs on.
    type Dist: Distance<Self::Elem> + Copy;

    /// The scorer, which the traversal takes once and evaluates every
    /// distance with.
    fn distance(&self) -> Self::Dist;

    /// Nodes the graph holds, which bounds every node index.
    fn nb_points(&self) -> usize;

    /// Where the descent starts.
    fn entry(&self) -> u32;

    /// The entry node's top level, which is the highest occupied layer.
    fn entry_level(&self) -> u8;

    /// Nodes whose top level is exactly `layer`.
    ///
    /// The layers partition the nodes rather than nest them, so this counts the
    /// points the layer owns and not the points that carry adjacency there.
    fn layer_len(&self, layer: usize) -> usize;

    /// One node's stored vector.
    fn vector(&self, node: u32) -> &[Self::Elem];

    /// The position of the record the node holds, which hits report and a
    /// filter is asked about, and the empty marker for a stranded node.
    fn position(&self, node: u32) -> usize;

    /// One node's neighbour list at one layer, empty where it has none.
    fn neighbours(&self, node: u32, layer: usize) -> &[u32];
}

/// A heap entry: one node ordered by its distance to the query.
///
/// The ordering is the distance alone, with a panic on a NaN, so equal
/// distances resolve by the heap's own sequence of comparisons. The node index
/// takes no part in the order. No NaN reaches a heap, since every distance a
/// traversal pushes passes [`farthest_if_nan`].
#[derive(Clone, Copy, Debug)]
pub(super) struct OrderedNode {
    pub(super) dist_to_ref: f32,
    pub(super) node: u32,
}

impl PartialEq for OrderedNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist_to_ref == other.dist_to_ref
    }
}

impl Eq for OrderedNode {}

impl PartialOrd for OrderedNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if !self.dist_to_ref.is_nan() && !other.dist_to_ref.is_nan() {
            self.dist_to_ref.partial_cmp(&other.dist_to_ref).unwrap()
        } else {
            // No NaN reaches a heap, since every distance a traversal pushes
            // passes `farthest_if_nan`, so this panic holds that rule.
            panic!("got a NaN in a distance");
        }
    }
}

/// Nodes already seen by one traversal, as one bit each.
///
/// Only the set membership is ever read, so this carries the membership and
/// nothing else: no hash, no allocation per visit, one allocation per search.
struct Visited {
    words: Vec<u64>,
}

impl Visited {
    fn new(nodes: usize) -> Self {
        Visited {
            words: vec![0u64; nodes.div_ceil(64)],
        }
    }

    /// Mark `node` visited, answering whether it already was.
    #[inline]
    fn test_and_set(&mut self, node: u32) -> bool {
        let word = &mut self.words[(node >> 6) as usize];
        let mask = 1u64 << (node & 63);
        let was = *word & mask != 0;
        *word |= mask;
        was
    }
}

/// Bytes one cache line holds on every target this ships to. Compiled where
/// the prefetch that reads it is.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
const CACHE_LINE: usize = 64;

/// Leading cache lines of a neighbour's vector to hint before it is scored.
///
/// The count is clamped to the lines the vector itself occupies, so a count at
/// or above a row's line count hints the row at every 64 bytes from its start
/// and nothing past it. Eight lines are 512 bytes, the length of a row of 128
/// `f32` values, and a longer row has its first eight lines hinted. Compiled
/// where the prefetch that reads it is.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
const PREFETCH_LINES: usize = 8;

/// Hint the memory system for the vectors a neighbour list is about to be
/// scored against.
///
/// A prefetch is a hint and nothing else. It moves no data the program can
/// observe, sets no flag, and the architecture defines it as unable to fault,
/// so this cannot change which page `search_layer` returns and cannot fail.
///
/// The `unsafe` is `_mm_prefetch`'s own, which `core::arch` marks unsafe
/// because it is a target feature intrinsic rather than because the operation
/// can go wrong. What this function has to get right is the pointer it forms,
/// since `ptr::add` outside an allocation is undefined whatever the instruction
/// does with the result. The line count is clamped to the lines the vector
/// itself occupies, so the last offset is strictly inside the slice and every
/// pointer formed here is in bounds of the arena the vector lives in.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline]
fn prefetch_vectors<G>(graph: &G, neighbours: &[u32])
where
    G: Topology + ?Sized,
{
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{_mm_prefetch, _MM_HINT_T0};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

    for &node in neighbours {
        let vector = graph.vector(node);
        let bytes = std::mem::size_of_val(vector);
        let base = vector.as_ptr() as *const i8;
        let lines = bytes.div_ceil(CACHE_LINE).min(PREFETCH_LINES);
        for line in 0..lines {
            // SAFETY: `line` is below `bytes.div_ceil(CACHE_LINE)`, so
            // `line * CACHE_LINE` is below `bytes` and the offset pointer is
            // inside the vector's own bytes rather than one past them. The
            // intrinsic is baseline on both of these targets, needs no runtime
            // detection, and issues a hint that reads nothing.
            unsafe { _mm_prefetch(base.add(line * CACHE_LINE), _MM_HINT_T0) };
        }
    }
}

/// The no-op every other target compiles.
///
/// `_mm_prefetch` is x86 only. There is no portable prefetch intrinsic on
/// stable Rust, so aarch64 and everything else get an empty function that
/// inlines away, and the traversal they run issues no hint. Nothing about the
/// page depends on which of the two is compiled.
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
#[inline]
fn prefetch_vectors<G>(_graph: &G, _neighbours: &[u32])
where
    G: Topology + ?Sized,
{
}

/// Search the graph over node indices.
///
/// The descent scans the pivot's list once per layer from the entry level down
/// to one, and moves to the nearest neighbour strictly nearer than the pivot,
/// the first in scan order among equals. The bottom search is [`search_layer`].
/// The width is `ef_arg.max(knbn)`, the cut is `knbn.min(ef)`, and the
/// filtered arm re-tests the predicate over the cut page, a test every hit
/// passes, since the result heap holds admitted points alone.
///
/// A neighbour is a `u32` read from the graph's own arena, so the traversal
/// allocates nothing per edge. The visited set is a bitset. The predicate is a
/// monomorphised `Fn`. There is no empty-graph early return, since the caller
/// answers the empty case before it calls here, and no negative-rank check,
/// since a node index is unsigned.
///
/// Every caller with a predicate passes `UNTIL_FULL`, and the bottom search
/// then ends only once its result heap holds `ef` entries or no candidate is
/// left. See [`search_layer`].
///
/// A distance that is not a number orders as the farthest. The entry's
/// distance and every distance the traversal keeps pass [`farthest_if_nan`]
/// before a heap compares them, so such a distance is positive infinity there
/// and on the page. An infinite distance traverses normally and scores the
/// page it returns. A non-finite query is refused by every ZeusDB entry point
/// before the seam.
pub(super) fn search<G, F, const UNTIL_FULL: bool>(
    graph: &G,
    data: &[G::Elem],
    knbn: usize,
    ef_arg: usize,
    filter: Option<&F>,
) -> Vec<GraphHit>
where
    G: Topology + ?Sized,
    F: Fn(&usize) -> bool,
{
    let dist_f = graph.distance();
    let entry = graph.entry();
    let mut dist_to_entry = farthest_if_nan(dist_f.eval(data, graph.vector(entry)));
    let mut pivot = entry;
    let mut new_pivot = None;

    for layer in (1..=graph.entry_level()).rev() {
        let mut has_changed = false;
        for &neighbour in graph.neighbours(pivot, layer as usize) {
            let tmp_dist = dist_f.eval(data, graph.vector(neighbour));
            if tmp_dist < dist_to_entry {
                new_pivot = Some(neighbour);
                has_changed = true;
                dist_to_entry = tmp_dist;
            }
        }
        if has_changed {
            pivot = new_pivot.expect("has_changed is only set beside new_pivot");
        }
    }

    let ef = ef_arg.max(knbn);
    let layer_to_search = (0..LAYERS)
        .find(|&layer| graph.layer_len(layer) > 0)
        .expect("a built graph holds at least one point");

    let neighbours_heap =
        search_layer::<G, F, UNTIL_FULL>(graph, data, pivot, ef, layer_to_search, filter);
    let neighbours = neighbours_heap.into_sorted_vec();
    let last = knbn.min(ef).min(neighbours.len());

    let mut hits = Vec::with_capacity(last);
    match filter {
        Some(admits) => {
            for point in &neighbours[..last] {
                let position = graph.position(point.node);
                if admits(&position) {
                    hits.push(GraphHit {
                        position,
                        distance: point.dist_to_ref,
                    });
                }
            }
        }
        None => {
            for point in &neighbours[..last] {
                hits.push(GraphHit {
                    position: graph.position(point.node),
                    distance: point.dist_to_ref,
                });
            }
        }
    }
    hits
}

/// The traversal of one layer, over node indices.
///
/// Positive distances in the result heap, negated distances in the candidate
/// heap, the entry admitted to the results only where the filter admits it,
/// `INFINITY` standing for the bound while the result heap is empty, the
/// candidate pushed before the filter is consulted, and the result heap trimmed
/// above `ef`. Two assertions hold that no NaN reaches a heap.
///
/// The loop ends when the nearest candidate lies farther than the farthest
/// result, with `UNTIL_FULL` only once the result heap also holds `ef`
/// entries, or when no candidate is left.
///
/// Every traversal under a predicate runs with `UNTIL_FULL`. The heap then
/// holds admitted points alone, so while fewer than `ef` are admitted the
/// traversal goes on past the farthest of them, and it reaches every admitted
/// point the layer connects to the entry before it ends with fewer. A
/// traversal with no predicate runs without it, being the unfiltered search
/// and the insertion's. Every candidate there stays in the heap until a trim
/// removes it, and a trim leaves `ef` entries, so the nearest candidate lies
/// past the farthest result only once the heap is full and the size test
/// would end no traversal the distance test alone does not. That instance
/// compiles with no size test in it.
pub(super) fn search_layer<G, F, const UNTIL_FULL: bool>(
    graph: &G,
    point: &[G::Elem],
    entry: u32,
    ef: usize,
    layer: usize,
    filter: Option<&F>,
) -> BinaryHeap<OrderedNode>
where
    G: Topology + ?Sized,
    F: Fn(&usize) -> bool,
{
    debug_assert!(
        UNTIL_FULL || filter.is_none(),
        "a traversal under a predicate runs with UNTIL_FULL"
    );
    let dist_f = graph.distance();
    let skiplist_size = ef.max(2);
    // One slot is the smallest width: at zero the trim would pop each point
    // pushed into an empty result heap, so a traversal under a filter that
    // refuses the entry would return nothing.
    let ef = ef.max(1);
    let mut return_points = BinaryHeap::with_capacity(skiplist_size);
    if graph.layer_len(layer) == 0 {
        return return_points;
    }

    let dist_to_entry_point = farthest_if_nan(dist_f.eval(point, graph.vector(entry)));
    let mut visited = Visited::new(graph.nb_points());
    visited.test_and_set(entry);

    let mut candidate_points = BinaryHeap::with_capacity(skiplist_size);
    candidate_points.push(OrderedNode {
        dist_to_ref: -dist_to_entry_point,
        node: entry,
    });
    let entry_admitted = match filter {
        None => true,
        Some(admits) => admits(&graph.position(entry)),
    };
    if entry_admitted {
        return_points.push(OrderedNode {
            dist_to_ref: dist_to_entry_point,
            node: entry,
        });
    }

    while let Some(c) = candidate_points.pop() {
        // The assertions test for a NaN and not for a sign. A distance can be
        // negative: `DotDist` returns `1 - dot`, and any inner product above
        // one gives one, which unnormalised input reaches routinely. Nothing in
        // the traversal needs the sign. The candidate heap is ordered by the
        // negated distance and the result heap by the distance,
        // `-(c.dist_to_ref) > f_dist_to_ref` is a comparison between two of
        // them, and none of that reads a sign bit.
        //
        // **The assertions catch a NaN**, against which every comparison is
        // false. Every distance a heap holds passed `farthest_if_nan`, so they
        // hold that no NaN reached one.
        assert!(!c.dist_to_ref.is_nan());
        let f_dist_to_ref = match return_points.peek() {
            Some(f) => {
                assert!(!f.dist_to_ref.is_nan());
                f.dist_to_ref
            }
            None => f32::INFINITY,
        };
        // With `UNTIL_FULL` the farthest result bounds the traversal only
        // once the result heap holds `ef` entries.
        if -(c.dist_to_ref) > f_dist_to_ref && (!UNTIL_FULL || return_points.len() >= ef) {
            return return_points;
        }
        // The vectors this list is about to be scored against, hinted before
        // the first of them is read. See `prefetch_vectors`.
        let neighbours = graph.neighbours(c.node, layer);
        prefetch_vectors(graph, neighbours);
        for &e in neighbours {
            if !visited.test_and_set(e) {
                let f_dist_to_p = match return_points.peek() {
                    Some(f) => f.dist_to_ref,
                    None => f32::INFINITY,
                };
                let e_dist_to_p = dist_f.eval(point, graph.vector(e));
                if e_dist_to_p < f_dist_to_p || return_points.len() < ef {
                    // A distance that is not a number is kept as the farthest.
                    // One the traversal does not keep is not tested.
                    let e_dist_to_p = farthest_if_nan(e_dist_to_p);
                    candidate_points.push(OrderedNode {
                        dist_to_ref: -e_dist_to_p,
                        node: e,
                    });
                    let admitted = match filter {
                        None => true,
                        Some(admits) => admits(&graph.position(e)),
                    };
                    if admitted {
                        return_points.push(OrderedNode {
                            dist_to_ref: e_dist_to_p,
                            node: e,
                        });
                        if return_points.len() > ef {
                            return_points.pop();
                        }
                    }
                }
            }
        }
    }
    return_points
}
