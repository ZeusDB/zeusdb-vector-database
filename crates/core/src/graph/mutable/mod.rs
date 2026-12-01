//! The mutable form of the graph, which is what construction writes into.
//!
//! The dump's own form is read-only by construction. Its node order is layer
//! major, so appending a node of level `l` means inserting into the middle of
//! the arena and renumbering every higher-layer node, which invalidates every
//! target. This is the same graph in a form a node can be appended to.
//!
//! # Node identity
//!
//! A node is a `u32` handed out in the order nodes arrive, and it never
//! changes. Loading adopts the dump's own order, which is layer major, so a
//! loaded graph numbers its nodes exactly as the dump does and the two can be
//! compared node for node. Insertion appends at the end whatever level it
//! drew. The level is carried per node in one byte rather than implied by the
//! node's position, which is the whole difference.
//!
//! Because the order is arbitrary rather than layer major, a save has to
//! recover the dump's (layer, rank) identity. [`DumpOrder`] does that in one
//! counting pass at save time, which is where the cost belongs: it is paid once
//! per save rather than held for the life of the index.
//!
//! # Adjacency
//!
//! Fixed-capacity slabs of targets, and no stored distance.
//!
//! Layer zero needs no indirection, because every node owns a layer zero slab:
//! node `n` holds slots `[n * base_cap, n * base_cap + base_cap)`. Only the
//! upper layers are sparse, holding `1 / (m - 1)` lists per node at the default
//! scale, so a node carries one `u32` naming its first upper list word and the
//! words of a node of level `L` are the `L` consecutive ones from there.
//!
//! **The graph holds targets alone.** The distance between a list's owner and
//! a target is the kernel's value between two stored vectors, both immutable,
//! and every kernel is symmetric to the bit, so the value is the same whichever
//! of the two is the query. The builder therefore recomputes it where it reads
//! it rather than holding an `f32` beside every target, which is what a layer
//! zero slab of `2 * m + 1` slots used to spend half its bytes on. What the
//! builder reads is bounded: a reverse link is placed into a list that is
//! already ordered, so [`MutableGraph::place_last`] evaluates the distance to
//! the entries a binary search touches and to nothing else. A dump records each
//! list in the order the graph holds it, with no distance, and a load installs
//! it in that order. The traversal reads no stored distance, since it scores
//! every neighbour against the query.
//!
//! ## The capacity is one slot above the vendored threshold
//!
//! `2 * m + 1` at layer zero and `m + 1` above. The vendored reverse update
//! pushes into a neighbour's list first and shrinks second, testing
//! `len > threshold` after the push, so a list transiently holds one more entry
//! than the threshold while patch 3's guarded pop chooses which entry to evict,
//! and the entry just pushed is itself a candidate. Reproducing that guard
//! means the structure has to be able to hold that state, so the overflow slot
//! is part of the layout rather than an implementation detail. A push into a
//! list already at capacity is refused: it is a state the vendored algorithm
//! cannot reach, so it is a bug rather than a growth event.
//!
//! # Lists above a node's own level
//!
//! **A node owns a list at every layer up to its span, and its span can exceed
//! its level.** This is what the vendored structure has always done, and what
//! the layout here reproduces: `Point::new` gives every point
//! sixteen layer vectors whatever level it was drawn at, and the builder writes
//! into the ones above the level from two directions.
//!
//! The descent writes there. Install site 1 records the entry point it passed at
//! each layer above the new point's own level into the new point's list there,
//! so a level zero point carries entries at layer five. That is the descent
//! residue.
//!
//! The reverse update writes there too, and that is what an append-only region
//! could not hold. `search_layer` seeds its result heap with the point it is
//! entered at whatever that point's level, so a search at layer `l` can return a
//! point of level below `l`. Every time a new point draws a level above every
//! level drawn before it, its own search at that layer is entered at the old
//! entry point and returns it, so the old entry point takes a reverse link at a
//! layer above its own level. From there it is reachable at that layer, so the
//! link is not a one-off: measured on a 2,000 point cosine graph at `m` 16,
//! 4,289 above-level lists exist, 4,287 of them holding one entry and two
//! holding ten and sixteen. **An above-level list grows, is ordered, is evicted
//! from and is counted into, exactly as a list at or below the level is.**
//!
//! So the layout carries them as ordinary lists, in two forms. A list at or
//! below its owner's level is **wide**: a descriptor holding an offset, a
//! length and an inbound counter, and `m + 1` slots in the target arena,
//! because install site 2 fills it wholesale. A list above the level is one
//! **word**, which is what 99.95 percent of them ever hold. The word is the
//! target itself where the list holds one entry, [`WORD_EMPTY`] where it holds
//! none, and otherwise the index of the wide descriptor the list was promoted
//! to. A word is promoted on the push that gives its list a second entry and
//! on the first time its owner is named at that layer, because the inbound
//! counter lives on the wide descriptor. Promotion fires on the order of the
//! entry level per graph, being the old entry points' lists. A descent residue
//! list is never pushed into and its owner is never named at that layer, since
//! no traversal reaches a node above its level except through the entry point
//! chain, so it stays one word for the life of the graph.
//!
//! A loaded node's list at or below its level that the dump leaves empty is
//! one empty word too. Install site 2 writes only the new node's lists, so
//! nothing fills such a list wholesale after a load, and it is promoted the
//! first time its owner is named at that layer, which is before anything is
//! pushed into it, exactly as a list above the level is. So a list at or below
//! its owner's level is wide unless it holds no entry and no list names its
//! owner there, and the storage a load builds follows the entries the dump
//! holds rather than the levels it declares: a declared level costs a word a
//! layer, and a wide list exists only where the dump fills a list or an entry
//! names its owner.
//!
//! Keeping these lists is not a choice. The vendored
//! descent increments the pivot's inbound counter at the layer it files the edge
//! at, and the overflow pop guard reads that counter, so a build that skips them
//! evicts different entries. And the traversal reads them, so a build that
//! cannot see them chooses different neighbours. See [`insert`].
//!
//! # The inbound counters
//!
//! One `u32` per node at layer zero and one per wide upper list, which is what
//! the guarded overflow pop reads. Every counter the vendored crate touches is
//! at a layer the target owns a list at, so the counters need no table of their
//! own: they sit in step with the lists they count into, and a list held as one
//! word is promoted the first time it is counted into.
//!
//! The vendored equivalent is a `[AtomicU32; 16]` on every point whatever its
//! level, which is 64 bytes per node against about four here at `m` 16, and
//! which carries a recorded read-then-act race on the parallel insertion path.
//! These are plain integers because the mutator is serialised.

#[cfg(any(test, feature = "test-support"))]
use super::dump::EachNeighbourhood;
#[cfg(test)]
use super::dump::LoadedPoint;
use super::dump::{EachLists, ListWalk, LoadedEdge, PointId};
use super::store::VectorStore;
use super::traverse::{self, Topology, LAYERS};
use super::{Distance, GraphHit, Held, Path};
use crate::distance::farthest_if_nan;
use crate::error::Error;
use crate::space::Position;

mod insert;
// The layout of the struct the traversal borrows, held to recorded figures.
#[cfg(test)]
mod layout_tests;
// The ceilings and the room an insertion is admitted under.
#[cfg(test)]
mod room_tests;

/// What phase one hands phase two, re-exported so the seam can name it without
/// the arena's own module being visible outside `mutable`.
pub use insert::Planned;

/// Naming no upper list, which is every node whose span is zero.
const NO_UPPER: u32 = u32::MAX;

/// An upper list word holding no entry.
const WORD_EMPTY: u32 = u32::MAX;

/// The bit that marks an upper list word as the index of a wide descriptor
/// rather than a target.
///
/// A target is a node index, so a node index has to stay below this bit and
/// away from [`WORD_EMPTY`], and so does a wide descriptor's index. Both are
/// held there by their ceilings, [`MAX_NODES`] and [`MAX_WIDE_LISTS`]; at the
/// smallest layer zero slab a graph of that many nodes holds twenty gigabytes
/// of targets.
const WORD_WIDE: u32 = 1 << 31;

/// The most nodes a graph holds, so that every node index is below
/// [`WORD_WIDE`].
const MAX_NODES: usize = WORD_WIDE as usize;

/// The most upper list words a graph holds. A node names its first word by a
/// `u32` offset and [`NO_UPPER`] names none, so a run that ends within this
/// ceiling starts below the marker.
const MAX_WORDS: usize = NO_UPPER as usize;

/// The most wide upper lists a graph holds, so that every wide descriptor's
/// index is below [`WORD_WIDE`].
const MAX_WIDE_LISTS: usize = WORD_WIDE as usize;

/// The most upper list slots a graph holds. A wide list names its first slot
/// by a `u32` offset, so a list that ends within this ceiling starts within
/// one.
const MAX_SLOTS: usize = u32::MAX as usize;

/// What each of a graph's four growing arenas can address.
///
/// The room an insertion is admitted under holds a graph to these, and so do
/// the loading constructors. A test lowers them through
/// [`GRAPH_CEILINGS`] to reach the refusals without gigabytes of graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphCeilings {
    /// Nodes.
    pub nodes: usize,
    /// Upper list words.
    pub words: usize,
    /// Wide upper lists.
    pub wide_lists: usize,
    /// Upper list slots.
    pub slots: usize,
}

impl GraphCeilings {
    /// The ceilings the layout sets.
    pub const LAYOUT: GraphCeilings = GraphCeilings {
        nodes: MAX_NODES,
        words: MAX_WORDS,
        wide_lists: MAX_WIDE_LISTS,
        slots: MAX_SLOTS,
    };

    /// The ceilings in the order [`ARENAS`] names the arenas.
    fn each(&self) -> [usize; 4] {
        [self.nodes, self.words, self.wide_lists, self.slots]
    }
}

// The ceilings this thread's graphs are held to, which a test lowers to reach
// the refusals without gigabytes of graph. Nothing outside the tests sees it.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    pub static GRAPH_CEILINGS: std::cell::Cell<GraphCeilings> =
        const { std::cell::Cell::new(GraphCeilings::LAYOUT) };
}

/// The ceilings a graph is held to.
#[cfg(any(test, feature = "test-support"))]
fn ceilings() -> GraphCeilings {
    GRAPH_CEILINGS.with(std::cell::Cell::get)
}

/// The ceilings a graph is held to.
#[cfg(not(any(test, feature = "test-support")))]
fn ceilings() -> GraphCeilings {
    GraphCeilings::LAYOUT
}

/// The four arenas a refusal names, in the order the room counts them.
const ARENAS: [&str; 4] = [
    "nodes",
    "upper list words",
    "wide upper lists",
    "upper list slots",
];

/// Where the nodes, the words, the wide lists and the slots sit in [`ARENAS`].
const NODES: usize = 0;
const WORDS: usize = 1;
const WIDE_LISTS: usize = 2;
const SLOTS: usize = 3;

/// What an insertion growing an arena past its ceiling breaks, which the room
/// the insertion was admitted under rules out.
const ADMITTED: &str = "an insertion is admitted under the room its level leaves, which holds \
                        every arena it grows within its ceiling";

/// Refuse `more` entries where an arena holding `held` cannot take them under
/// `ceiling`, in the words a loading constructor refuses a dump in.
fn within(arena: usize, held: usize, more: usize, ceiling: usize) -> Result<(), String> {
    let total = held.saturating_add(more);
    if total > ceiling {
        return Err(format!(
            "the graph's {} would number {} and the graph can address {}",
            ARENAS[arena], total, ceiling
        ));
    }
    Ok(())
}

/// The room a graph has for insertions, and what the insertions a caller has
/// admitted and not yet installed may take of it.
///
/// One insertion at level `L`, meeting an entry level `E`, grows each arena by
/// at most what [`GraphRoom::bound`] gives, whatever the records around it
/// do. It appends one node. Its own run of words is the higher of `L` and the
/// highest layer its descent files an edge at, which is at most `E`, and
/// where `L` is above `E` the old entry point is named at layer `L` and its
/// run is regrown to `L` words. It opens a wide list at every layer up to
/// `L`, and its search promotes at most one list a layer it visits, being the
/// list of the node a layer's search starts from, since a node any list
/// names at a layer already holds a wide list there. Each wide list takes
/// `m + 1` slots.
///
/// The admitted insertions install in the order they were admitted, so each
/// meets the higher of the graph's entry level and the levels admitted before
/// it, which is the entry level the room carries forward.
pub struct GraphRoom {
    /// `max_nb_connection`, which sets a wide list's slots.
    m: usize,
    /// The graph's own entry level, which an insertion admitted alone meets,
    /// and `None` where the graph holds no node.
    entry: Option<usize>,
    /// The entry level the next admitted insertion meets, and `None` where
    /// neither the graph nor an admitted insertion holds a node.
    top: Option<usize>,
    /// What each arena holds, in the order of [`ARENAS`].
    held: [usize; 4],
    /// What the admitted insertions may add to each.
    admitted: [usize; 4],
    /// What each arena can address.
    ceilings: [usize; 4],
}

impl GraphRoom {
    /// The most one insertion at `level` can add to each arena, meeting the
    /// entry level `top`. The first node of an empty graph searches nothing,
    /// so it adds its own run and its own lists alone.
    fn bound(&self, level: usize, top: Option<usize>) -> [usize; 4] {
        let (words, wide) = match top {
            None => (level, level),
            Some(top) => {
                let reach = top.max(level);
                let regrown = if level > top { level } else { 0 };
                (reach + regrown, level + reach)
            }
        };
        [1, words, wide, wide.saturating_mul(self.m + 1)]
    }

    /// What each arena holds, as nodes, upper list words, wide upper lists
    /// and upper list slots, for a test that sets a ceiling against them.
    #[cfg(any(test, feature = "test-support"))]
    pub fn held(&self) -> [usize; 4] {
        self.held
    }

    /// Admit one insertion at `level`, or refuse it with the arena it could
    /// take past its ceiling.
    ///
    /// The refusal says whether the insertion would have fit with nothing
    /// admitted before it. Where it would, the graph has room for it and the
    /// call admitting it is what is too large to place at once, and where it
    /// would not, the graph is full for an insertion at that level. A refused
    /// insertion adds nothing to what the room has admitted.
    pub fn take(&mut self, level: usize) -> Result<(), Error> {
        let needed = self.bound(level, self.top);
        let passes = |admitted: &[usize; 4], needed: &[usize; 4]| {
            (0..ARENAS.len()).find(|&arena| {
                self.held[arena]
                    .saturating_add(admitted[arena])
                    .saturating_add(needed[arena])
                    > self.ceilings[arena]
            })
        };
        let Some(arena) = passes(&self.admitted, &needed) else {
            for (admitted, needed) in self.admitted.iter_mut().zip(needed) {
                *admitted = admitted.saturating_add(needed);
            }
            self.top = Some(self.top.map_or(level, |top| top.max(level)));
            return Ok(());
        };
        let alone = self.bound(level, self.entry);
        let (arena, needed, call) = match passes(&[0; 4], &alone) {
            None => (arena, needed[arena], true),
            Some(full) => (full, alone[full], false),
        };
        Err(Error::GraphFull {
            arena: ARENAS[arena],
            held: self.held[arena],
            admitted: self.admitted[arena],
            needed,
            ceiling: self.ceilings[arena],
            call,
            rebuild: false,
        })
    }
}

/// Bytes the creation-time reservation may ask the allocator for.
///
/// `Vec::with_capacity` aborts the process on allocation failure rather than
/// unwinding, so a reservation too large for the machine cannot be turned into a
/// Python exception after the fact. `expected_size` is a hint that bounds no
/// behaviour, so capping what it reserves costs a caller nothing beyond the
/// reallocations of a build larger than this budget. See [`MutableGraph::new`].
///
/// 128 mebibytes holds 21,224 records at dimension 1,536 and `m` 16, 199,728 at
/// dimension 128, and 663,956 at the dimension 8 that
/// `test_empty_index_at_a_large_declared_size_stays_under_the_bound` declares
/// five million records at. That test is what fixes the order of magnitude: it
/// requires an empty index to commit under 256 MB and under 64 bytes per
/// declared record whatever it declares, and this budget is what keeps both true
/// now that a declared record reserves the graph's own copy of its vector rather
/// than one pointer.
///
/// What it costs is reallocation on a build past the budget. The arenas grow
/// geometrically, so a 50,000 record build at dimension 1,536 crosses it twice
/// and moves roughly 400 MB in total.
pub(super) const RESERVE_BYTES: usize = 1 << 27;

/// Records the reservation is taken for, being `expected_size` or as many as
/// [`RESERVE_BYTES`] holds, whichever is smaller.
///
/// The per record cost is the whole of what [`MutableGraph::new`] reserves, in
/// step with what [`MutableGraph::memory_bytes`] prices: the six per node
/// arrays, the graph's own copy of the vector, the layer zero slab, one upper
/// list word per expected span, and the share of a wide list a node is expected
/// to own, which is one list of `m + 1` slots and a ten byte descriptor for
/// every `m - 1` nodes.
pub(super) fn reserved_records<T>(
    dim: usize,
    m: usize,
    span: usize,
    expected_size: usize,
) -> usize {
    const PER_NODE_ARRAYS: usize = 8 + 1 + 2 + 4 + 4 + 1;
    let per_record = PER_NODE_ARRAYS
        + dim * std::mem::size_of::<T>()
        + (2 * m + 1) * std::mem::size_of::<u32>()
        + span * std::mem::size_of::<u32>()
        + wide_list_bytes(m).div_ceil(wide_lists_per(m));
    expected_size.min((RESERVE_BYTES / per_record.max(1)).max(1))
}

/// Bytes one wide upper list costs, being its descriptor and its `m + 1`
/// slots.
fn wide_list_bytes(m: usize) -> usize {
    4 + 2 + 4 + (m + 1) * std::mem::size_of::<u32>()
}

/// Nodes per wide upper list a graph at `m` is expected to hold.
///
/// A node of level `L` owns `L` lists at or below its level, and the expected
/// level under the exponential law at scale `1 / ln(m)` is `1 / (m - 1)`. So
/// one node in `m - 1` owns a wide list, before the handful the entry point
/// chain promotes.
fn wide_lists_per(m: usize) -> usize {
    m.saturating_sub(1).max(1)
}

/// Upper lists a node of a graph this size is expected to own, which is the
/// entry level such a graph reaches rather than the expected level of one node.
///
/// The descent files an edge into the new point's list at every layer from the
/// entry level down to its own level plus one, so a node's span is the entry
/// level at the moment it arrived. `log(n) / log(m)` is where the top of an
/// exponential level distribution at scale `1 / ln(m)` lands.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a span from f64, a cast that saturates, held below LAYERS by the min on its line"
)]
fn expected_span(m: usize, expected_size: usize) -> usize {
    if expected_size < 2 || m < 2 {
        return 0;
    }
    let span = (expected_size as f64).ln() / (m as f64).ln();
    (span.ceil() as usize).min(LAYERS - 1)
}

/// One chosen edge, as phase one hands it to phase two and as the sort orders
/// it.
///
/// This type used to carry no derives at all, because the sorts were
/// `sort_unstable` and that dispatches on the element type: a `Copy` pair of
/// eight bytes takes a different path from a non-`Copy` one and orders equal
/// keys differently from length 21 up. Reproducing the vendored builder's
/// permutation meant matching its `Vec<Arc<PointWithOrder>>` on both counts.
///
/// The sorts are stable now, so the permutation over equal keys is the
/// insertion order whatever the element is, and the constraint is gone with the
/// sort that imposed it. `the_entry_sort_keeps_its_insertion_order` holds the
/// property that replaced it.
///
/// The width still matters, for a different reason. A stable sort takes scratch
/// space, and the standard library serves it from a 4 KiB stack buffer whenever
/// the request fits, reaching the allocator only above that. At eight bytes a
/// list would have to run past 512 entries to allocate, and the longest one the
/// index can build is `2 * m + 1`, which is 129 at the largest `m` accepted.
/// `an_entry_is_eight_bytes` holds the width so that argument stays checkable.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    /// Distance from the new point to the target, as the traversal computed it.
    pub(super) dist: f32,
    /// The node the edge points at.
    pub(super) target: u32,
}

/// The order both sorts impose, which is the vendored `PointWithOrder` order:
/// the distance alone, with the same panic on a NaN.
fn by_distance(a: &Entry, b: &Entry) -> std::cmp::Ordering {
    if !a.dist.is_nan() && !b.dist.is_nan() {
        a.dist.partial_cmp(&b.dist).unwrap()
    } else {
        panic!("got a NaN in a distance");
    }
}

/// A list of entries at the given distances, for the sort order test.
#[cfg(test)]
pub(super) fn entries_for_test(dists: &[f32]) -> Vec<Entry> {
    dists
        .iter()
        .enumerate()
        .map(|(i, &dist)| Entry {
            dist,
            target: i as u32,
        })
        .collect()
}

/// The sort every list maintenance site runs, for the sort order test.
#[cfg(test)]
pub(super) fn sort_entries_for_test(entries: &mut [Entry]) {
    entries.sort_by(by_distance);
}

/// Which arena one list's slots sit in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slab {
    /// The layer zero slab, `2 * m + 1` slots a node.
    Base,
    /// One upper list word, holding the target itself or nothing.
    Inline,
    /// A wide upper list, `m + 1` slots in the upper target arena.
    Wide,
}

/// The mutable graph: an arena of nodes, a vector slab, and slab adjacency.
///
/// Generic exactly as the vendored `Hnsw` is generic, over the element type the
/// vectors hold and the distance evaluated between a query and a stored vector.
pub(super) struct MutableGraph<T, D> {
    /// Values per stored vector.
    dim: usize,
    /// `max_nb_connection`.
    m: usize,
    /// Width the insertion traversal runs at.
    ef_construction: usize,
    /// The level generator's scale, as a dump records it.
    level_scale: f64,
    /// Node the traversal starts from.
    entry: u32,
    /// The entry node's level, which is the highest occupied layer.
    entry_level: u8,
    /// `layer_counts[l]` is the number of nodes whose level is exactly `l`,
    /// which is what the dump's layer table records.
    layer_counts: [u32; LAYERS],

    /// The id each node was inserted under, which the dump records.
    origin_ids: Vec<usize>,
    /// Each node's top level.
    levels: Vec<u8>,
    /// The position of the record each node holds, indexed by node, and
    /// [`Position::NONE`] for a stranded node, being one whose record was
    /// removed or overwritten.
    ///
    /// What a traversal reports for each hit and asks a filter about for each
    /// candidate, so one read tells it which record a node holds and whether
    /// it holds one. Written by the same append that writes
    /// [`Self::origin_ids`], and set to the empty marker where the index
    /// strands the node. The index keeps the other direction, from a position
    /// to its node, and the two are written together under the index's write
    /// guard.
    record_of: Vec<u32>,

    /// Layer zero targets, node `n` at `[n * base_cap, ..)`.
    base_targets: Vec<u32>,
    /// Entries in each node's layer zero list.
    base_len: Vec<u16>,
    /// Lists at layer zero naming this node, which the overflow pop guard
    /// reads before it evicts.
    base_in_degree: Vec<u32>,

    /// The first upper list word a node owns, or [`NO_UPPER`] where it owns
    /// none. A node's words for layers `1..=span` are the consecutive ones
    /// from there.
    upper_first: Vec<u32>,
    /// The highest layer each node owns a list at, which is at least its level
    /// and can exceed it. Zero means it owns no upper list.
    upper_span: Vec<u8>,

    /// One word per upper list: the target where the list holds one entry,
    /// [`WORD_EMPTY`] where it holds none, and the index of a wide
    /// descriptor under [`WORD_WIDE`] where it has been promoted.
    upper_word: Vec<u32>,

    /// Where each wide list's `m + 1` slots start in [`Self::upper_targets`].
    wide_at: Vec<u32>,
    /// Entries in each wide list.
    wide_len: Vec<u16>,
    /// Lists naming this wide list's owner at this list's layer, in step
    /// with [`Self::wide_len`].
    wide_in_degree: Vec<u32>,

    /// Upper layer targets, one wide list's slots at `[wide_at[i], ..)`.
    upper_targets: Vec<u32>,

    /// Times the reverse update pushed an entry past its layer's cap and had to
    /// remove one. The vendored counterpart is a process-wide static, which
    /// cannot be attributed to one graph; this is per graph.
    overflows: u64,
    /// Times the guard skipped the farthest entry because removing it would
    /// have taken its target to zero inbound links.
    saves: u64,
    /// Times no candidate qualified and the guard removed the farthest entry,
    /// which is the unmodified crate behaviour.
    fallbacks: u64,

    /// The distance, evaluated between the query and a stored vector.
    dist_f: D,

    /// The element type the store beside this graph holds.
    ///
    /// The graph itself holds no vector, so nothing else here mentions `T`.
    /// Keeping the parameter is what stops a graph of one element type being
    /// bound to a store of another, which is the mistake the type system was
    /// catching before the vectors moved out.
    _elem: std::marker::PhantomData<T>,
}

impl<T, D> MutableGraph<T, D>
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
{
    /// Build the structure from the topology the dump reader produces.
    ///
    /// The same acceptance rules as the vendored `Hnsw::from_loaded_points`,
    /// because both are fed the same parsed dump and have to agree on what a
    /// malformed one is, plus one rule the other does not need. A neighbour
    /// list longer than the cap its layer allows is
    /// refused, since the vendored builder cannot produce one and this layout
    /// caps a list at what the guarded pop needs. A refusal reaches the loader's
    /// rebuild path, which is what every other refusal reaches too.
    ///
    /// Each list is ordered by its entries' distances and the distances are
    /// then dropped, since the structure holds targets alone. Every one is
    /// checked finite first. A parse of a version 2 dump gives every entry a
    /// distance of zero, so its lists keep the order they were written in.
    ///
    /// Nodes are numbered in the order the dump streams them, which is layer
    /// major, so a loaded graph's node indices match the dump's exactly. Each
    /// node takes the rank of its origin id as its position, which is the
    /// graph whose every node holds a record.
    #[cfg(test)]
    pub(super) fn from_loaded(
        points_by_layer: Vec<Vec<LoadedPoint<T>>>,
        entry_point: PointId,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        dist_f: D,
    ) -> Result<(Self, VectorStore<T>), String> {
        let layer_counts: Vec<usize> = points_by_layer.iter().map(Vec::len).collect();
        let dim = points_by_layer
            .iter()
            .find_map(|layer| layer.first())
            .map_or(0, |point| point.data.len());
        let origins: Vec<usize> = points_by_layer
            .iter()
            .flatten()
            .map(|point| point.origin_id)
            .collect();
        let mut order: Vec<u32> = (0..origins.len() as u32).collect();
        order.sort_by_key(|&node| origins[node as usize]);
        let mut record_of = vec![Position::NONE; origins.len()];
        for (rank, &node) in order.iter().enumerate() {
            record_of[node as usize] = rank as u32;
        }
        let mut points = points_by_layer.into_iter().flatten();
        Self::from_points(
            &layer_counts,
            dim,
            entry_point,
            m,
            ef_construction,
            level_scale,
            dist_f,
            record_of,
            || {
                points
                    .next()
                    .ok_or_else(|| "the graph dump ran out of points".to_string())
            },
        )
    }

    /// Build a graph from points handed out one at a time in (layer, rank)
    /// order, `layer_counts[l]` of them at layer `l`, each holding `dim`
    /// values and its lists, every list a block of its own, each node filed
    /// at the position `record_of` gives it.
    ///
    /// A point's vector goes into the store as it arrives. The tests build
    /// through this, and [`Self::from_loaded`] is the same over points already
    /// collected. The reader builds through [`Self::from_adjacency`], which
    /// applies the same rules in the same order and installs every list the
    /// same way.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_points(
        layer_counts_in: &[usize],
        dim: usize,
        entry_point: PointId,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        dist_f: D,
        record_of: Vec<u32>,
        mut next: impl FnMut() -> Result<LoadedPoint<T>, String>,
    ) -> Result<(Self, VectorStore<T>), String> {
        let (layer_counts, layer_offsets, nb_point) =
            loading_layout(layer_counts_in, m, level_scale)?;
        if record_of.len() != nb_point {
            return Err(format!(
                "the graph holds {} points and {} positions",
                nb_point,
                record_of.len()
            ));
        }
        let mut graph = Self::loading_shell(
            layer_counts,
            nb_point,
            dim,
            m,
            ef_construction,
            level_scale,
            dist_f,
            Vec::with_capacity(nb_point),
            record_of,
        );

        let mut store = VectorStore::with_capacity(dim, nb_point);
        let mut lists: Vec<Vec<u32>> = Vec::new();
        let mut ordered: Vec<(f32, u32)> = Vec::new();
        for (layer, &count) in layer_counts_in.iter().enumerate() {
            for rank in 0..count {
                let point = next()?;
                let node = layer_offsets[layer] + rank as u32;
                if point.data.len() != dim {
                    return Err(format!(
                        "the point at layer {} rank {} holds {} values where the graph holds {}",
                        layer,
                        rank,
                        point.data.len(),
                        dim
                    ));
                }
                if point.neighbours.len() > LAYERS {
                    return Err(format!(
                        "the point at layer {} rank {} carries adjacency for {} layers and \
                         a point carries at most {}",
                        layer,
                        rank,
                        point.neighbours.len(),
                        LAYERS
                    ));
                }
                graph.origin_ids.push(point.origin_id);
                graph.levels.push(layer as u8);
                store.append(point.data);

                lists.clear();
                for list in point.neighbours.into_iter() {
                    let mut targets: Vec<u32> = Vec::with_capacity(list.len());
                    ordered_targets(&list, &layer_offsets, &mut ordered, &mut targets)?;
                    lists.push(targets);
                }
                graph.install_point(node, layer, rank, &lists)?;
            }
        }
        graph.finish_loading(entry_point, &layer_offsets)?;
        Ok((graph, store))
    }

    /// Build the graph a dump's lists describe, walked node by node in layer
    /// then rank order, `layer_counts[l]` nodes at layer `l`, the nodes taking
    /// `origin_ids` in the same order and the positions `record_of` gives
    /// them, which the reader numbered against the mappings.
    ///
    /// Every list goes from the walk into the slab its node owns, in the order
    /// the walk hands it, through buffers kept from one node to the next, so
    /// the build allocates nothing a list. The rules are the ones the tests'
    /// `from_points` applies, in the same order and in the same words. A
    /// refusal hands `origin_ids` and `record_of` back, so a reader whose
    /// topology will not build still holds what its rows are filed by.
    ///
    /// The rows are not part of it. The reader streams them into the store.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_adjacency(
        layer_counts_in: &[usize],
        dim: usize,
        entry_point: PointId,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        dist_f: D,
        origin_ids: Vec<usize>,
        record_of: Vec<u32>,
        mut walk: impl ListWalk,
    ) -> Result<Self, NotBuilt> {
        let (layer_counts, layer_offsets, nb_point) =
            match loading_layout(layer_counts_in, m, level_scale) {
                Ok(layout) => layout,
                Err(reason) => {
                    return Err(NotBuilt {
                        reason,
                        origin_ids,
                        record_of,
                    })
                }
            };
        if origin_ids.len() != nb_point {
            return Err(NotBuilt {
                reason: format!(
                    "the graph holds {} points and {} origin ids",
                    nb_point,
                    origin_ids.len()
                ),
                origin_ids,
                record_of,
            });
        }
        debug_assert_eq!(
            record_of.len(),
            nb_point,
            "the reader numbers every node it reads an origin id for"
        );
        let mut graph = Self::loading_shell(
            layer_counts,
            nb_point,
            dim,
            m,
            ef_construction,
            level_scale,
            dist_f,
            origin_ids,
            record_of,
        );

        let mut lists: Vec<Vec<u32>> = Vec::new();
        for (layer, &count) in layer_counts_in.iter().enumerate() {
            for rank in 0..count {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a rank within its layer's count, which loading_layout holds below 2^31"
                )]
                let node = layer_offsets[layer] + rank as u32;
                let list_count = match walk.next_lists(&layer_offsets, &mut lists) {
                    Ok(list_count) => list_count,
                    Err(reason) => return Err(graph.not_built(reason)),
                };
                if list_count > LAYERS {
                    return Err(graph.not_built(format!(
                        "the point at layer {} rank {} carries adjacency for {} layers and \
                         a point carries at most {}",
                        layer, rank, list_count, LAYERS
                    )));
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a layer of the layer table, below LAYERS, 16"
                )]
                graph.levels.push(layer as u8);
                if let Err(reason) = graph.install_point(node, layer, rank, &lists[..list_count]) {
                    return Err(graph.not_built(reason));
                }
            }
        }
        if let Err(reason) = graph.finish_loading(entry_point, &layer_offsets) {
            return Err(graph.not_built(reason));
        }
        Ok(graph)
    }

    /// A refusal of the loading constructor, carrying back what it took.
    fn not_built(self, reason: String) -> NotBuilt {
        NotBuilt {
            reason,
            origin_ids: self.origin_ids,
            record_of: self.record_of,
        }
    }

    /// The graph a loading constructor fills: the per node arrays sized for
    /// `nb_point` nodes, the layer zero slab whole, the positions the reader
    /// numbered, and the upper regions empty, since a span is a property of
    /// the file and is not known until the walk reaches the node.
    #[allow(clippy::too_many_arguments)]
    fn loading_shell(
        layer_counts: [u32; LAYERS],
        nb_point: usize,
        dim: usize,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        dist_f: D,
        origin_ids: Vec<usize>,
        record_of: Vec<u32>,
    ) -> Self {
        let base_cap = 2 * m + 1;
        MutableGraph {
            dim,
            m,
            ef_construction,
            level_scale,
            entry: 0,
            entry_level: 0,
            layer_counts,
            origin_ids,
            levels: Vec::with_capacity(nb_point),
            record_of,
            base_targets: vec![0u32; nb_point * base_cap],
            base_len: vec![0u16; nb_point],
            base_in_degree: vec![0u32; nb_point],
            upper_first: Vec::with_capacity(nb_point),
            upper_span: Vec::with_capacity(nb_point),
            upper_word: Vec::new(),
            wide_at: Vec::new(),
            wide_len: Vec::new(),
            wide_in_degree: Vec::new(),
            upper_targets: Vec::new(),
            overflows: 0,
            saves: 0,
            fallbacks: 0,
            dist_f,
            _elem: std::marker::PhantomData,
        }
    }

    /// Open one node's lists and install the ordered ones its point carries.
    ///
    /// The span is the highest layer the point carries an entry at, and at
    /// least its own level, so a node carrying entries above its level owns
    /// lists there, as a built graph's nodes do. A list at or below its
    /// owner's level that the point fills is wide, as insertion opens it, and
    /// one the point leaves empty is an empty word, so the level the dump files
    /// a node at costs a word a layer and no slot. A list above its owner's
    /// level holding one entry is one word, and one holding more is promoted,
    /// which is the state a built graph holds an old entry point's list in. A
    /// list longer than the cap its layer allows is refused, since no build
    /// produces one.
    fn install_point(
        &mut self,
        node: u32,
        layer: usize,
        rank: usize,
        lists: &[Vec<u32>],
    ) -> Result<(), String> {
        let mut span = layer;
        for (list_layer, list) in lists.iter().enumerate() {
            if !list.is_empty() {
                span = span.max(list_layer);
            }
        }
        self.try_open_node(span, |list_layer| {
            list_layer <= layer && lists.get(list_layer).is_some_and(|list| !list.is_empty())
        })?;

        for (list_layer, list) in lists.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let cap = if list_layer == 0 {
                self.base_cap()
            } else {
                self.upper_cap_full()
            };
            if list.len() > cap {
                return Err(format!(
                    "the point at layer {} rank {} carries {} neighbours at layer {} \
                     and a list holds {}",
                    layer,
                    rank,
                    list.len(),
                    list_layer,
                    cap
                ));
            }
            self.install_loaded_list(node, list_layer, list)?;
        }
        Ok(())
    }

    /// The inbound counters, the trims and the entry point, which close both
    /// loading constructors.
    fn finish_loading(
        &mut self,
        entry_point: PointId,
        layer_offsets: &[u32; LAYERS + 1],
    ) -> Result<(), String> {
        // The inbound counters, rebuilt from the edges just installed. Every
        // edge counts at the layer its own list sits at, the lists above a
        // node's level included, because an insertion counts those too and
        // the overflow pop guard reads the total.
        //
        // A second pass rather than a bump beside each install, because an
        // edge may name a node the walk has not reached yet. A target named at
        // a layer it owns no list at takes one there.
        //
        // Each edge is counted as it is read rather than collected first. A
        // span grown on the way is a node's, and the list it opens is empty,
        // so what the pass reads is the edges the walk installed and nothing
        // else, in the order it would have collected them.
        //
        // A span grown or a list promoted here takes words, wide lists and
        // slots the walk did not, so each is held to its ceiling as it grows.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the node count, held below 2^31 by append_node and loading_layout"
        )]
        for node in 0..self.origin_ids.len() as u32 {
            for layer in 0..=self.span(node) {
                for slot in 0..self.list_len(node, layer) {
                    let target = self.target_at(node, layer, slot);
                    self.try_grow_span(target, layer)?;
                    self.try_bump_in_degree(target, layer, 1)?;
                }
            }
        }

        // Trimming makes every buffer's capacity its length, which is what lets
        // `memory_bytes` be checked against the counts rather than believed. The
        // upper regions are the ones whose size is not known before the walk,
        // because a span is a property of the file, and the counters' pass
        // above promotes every word an entry names, being the entry point
        // chain's lists above their level and any empty list at or below its
        // owner's level, so the trim comes after it.
        self.record_of.shrink_to_fit();
        self.upper_word.shrink_to_fit();
        self.wide_at.shrink_to_fit();
        self.wide_len.shrink_to_fit();
        self.wide_in_degree.shrink_to_fit();
        self.upper_targets.shrink_to_fit();

        let entry_layer = entry_point.0 as usize;
        let entry_span = if entry_layer < LAYERS {
            self.layer_counts[entry_layer]
        } else {
            0
        };
        if entry_layer >= LAYERS || entry_point.1 < 0 || entry_point.1 as u32 >= entry_span {
            return Err(format!(
                "the entry point sits at layer {} rank {} and no point is there",
                entry_point.0, entry_point.1
            ));
        }
        self.entry = layer_offsets[entry_layer] + entry_point.1 as u32;
        self.entry_level = entry_point.0;
        Ok(())
    }

    /// An empty graph, ready to be built by insertion.
    ///
    /// `expected_size` sizes the reservation and nothing else. It is the same
    /// hint `Hnsw::new` takes and it bounds no behaviour, so a graph that
    /// outgrows it grows geometrically from there. Overshooting it costs the
    /// per node arithmetic in `memory_bytes` per unused record, of which the
    /// layer zero slab at `(2m + 1) * 4` is nearly all; the unpatched vendored
    /// reservation this replaces cost 3,025 bytes per unused record.
    ///
    /// The upper words are reserved at one per expected span per node, which
    /// is the entry level a graph this size reaches rather than a bound, and
    /// the wide lists at one per `m - 1` nodes, which is the expected level.
    /// Both are expectations rather than bounds, so they are the regions a
    /// build can grow past.
    ///
    /// # The reservation is capped in bytes
    ///
    /// A declared record costs far more here than it did in the structure this
    /// replaces, because the reservation covers the graph's own copy of the
    /// vector and its layer zero slab where the vendored one covered a single
    /// `Arc` slot. That was measured at 8.02 bytes per declared record, and
    /// `expected_size` is capped at 100 million on the strength of it, which put
    /// the creation-time reservation at 764 MB. The same declaration here at
    /// dimension 1,536 asks for 632 GB, and `Vec::with_capacity` aborts the
    /// process on allocation failure rather than unwinding, so that is a
    /// declaration a caller could make and never see an exception for.
    ///
    /// [`RESERVE_BYTES`] is what stops it. The reservation is taken for as many
    /// records as fit in that budget and no more, and a build that passes the
    /// budget grows geometrically from there exactly as one that passed
    /// `expected_size` would. A caller cannot observe the difference except in
    /// the reallocations of a build larger than the budget, which is the trade
    /// made in place of aborting.
    pub(super) fn new(
        dim: usize,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        expected_size: usize,
        dist_f: D,
    ) -> Result<(Self, VectorStore<T>), String> {
        let (mut graph, mut store) =
            Self::unreserved(dim, m, ef_construction, level_scale, dist_f)?;
        graph.reserve_declared(&mut store, expected_size);
        Ok((graph, store))
    }

    /// An empty graph that has asked the allocator for nothing, and is in
    /// every other respect the graph [`MutableGraph::new`] builds.
    ///
    /// A collection the loader fills from a directory starts from one, since a
    /// load replaces the graph whenever the directory holds a record, and
    /// [`MutableGraph::reserve_declared`] gives it the reservation where the
    /// collection keeps it.
    pub(super) fn unreserved(
        dim: usize,
        m: usize,
        ef_construction: usize,
        level_scale: f64,
        dist_f: D,
    ) -> Result<(Self, VectorStore<T>), String> {
        if dim == 0 {
            return Err("a graph holds vectors of at least one value".to_string());
        }
        if m == 0 || m > 256 {
            return Err(format!(
                "max_nb_connection is between 1 and 256 and this graph declares {}",
                m
            ));
        }
        if !level_scale.is_finite() || level_scale <= 0. {
            return Err(format!(
                "the level scale is a positive finite number and this graph declares {}",
                level_scale
            ));
        }
        Ok((
            MutableGraph {
                dim,
                m,
                ef_construction,
                level_scale,
                entry: 0,
                entry_level: 0,
                layer_counts: [0u32; LAYERS],
                origin_ids: Vec::new(),
                levels: Vec::new(),
                record_of: Vec::new(),
                base_targets: Vec::new(),
                base_len: Vec::new(),
                base_in_degree: Vec::new(),
                upper_first: Vec::new(),
                upper_span: Vec::new(),
                upper_word: Vec::new(),
                wide_at: Vec::new(),
                wide_len: Vec::new(),
                wide_in_degree: Vec::new(),
                upper_targets: Vec::new(),
                overflows: 0,
                saves: 0,
                fallbacks: 0,
                dist_f,
                _elem: std::marker::PhantomData,
            },
            VectorStore::with_capacity(dim, 0),
        ))
    }

    /// Reserve what `expected_size` declares, on a graph that holds no node.
    ///
    /// Buffer for buffer the request [`MutableGraph::new`] makes, so a graph
    /// built without a reservation and given one here holds exactly what one
    /// built with it holds.
    ///
    /// The expected span is what sizes the word arena. Almost every node ends
    /// up owning a list at every layer from one up to the entry level, because
    /// the descent files one there, so the arena is sized by the entry level a
    /// graph of `expected_size` points reaches rather than by the far smaller
    /// expected level. It is a property of the declared size rather than of
    /// the reservation, so it is taken before the cap.
    pub(super) fn reserve_declared(&mut self, store: &mut VectorStore<T>, expected_size: usize) {
        let span = expected_span(self.m, expected_size);
        let reserved = reserved_records::<T>(self.dim, self.m, span, expected_size);
        let words = reserved * span;
        let wide = reserved.div_ceil(wide_lists_per(self.m));
        let base_cap = self.base_cap();
        store.reserve_for(reserved);
        reserve_exactly(&mut self.origin_ids, reserved);
        reserve_exactly(&mut self.levels, reserved);
        reserve_exactly(&mut self.record_of, reserved);
        reserve_exactly(&mut self.base_targets, reserved * base_cap);
        reserve_exactly(&mut self.base_len, reserved);
        reserve_exactly(&mut self.base_in_degree, reserved);
        reserve_exactly(&mut self.upper_first, reserved);
        reserve_exactly(&mut self.upper_span, reserved);
        reserve_exactly(&mut self.upper_word, words);
        reserve_exactly(&mut self.wide_at, wide);
        reserve_exactly(&mut self.wide_len, wide);
        reserve_exactly(&mut self.wide_in_degree, wide);
        reserve_exactly(&mut self.upper_targets, wide * (self.m + 1));
    }

    /// The position of the record one node holds, or [`Position::NONE`]
    /// where the node is stranded.
    pub(super) fn record_of(&self, node: u32) -> u32 {
        self.record_of[node as usize]
    }

    /// Every node's position, indexed by node, for a pass over the nodes.
    pub(super) fn records(&self) -> &[u32] {
        &self.record_of
    }

    /// Nodes the positions by node have room for, being the reservation a
    /// declared size takes before the first insertion.
    pub(super) fn record_capacity(&self) -> usize {
        self.record_of.capacity()
    }

    /// Every node's position, indexed by node, to write, for a pass that
    /// files the records a load holds.
    pub(super) fn records_mut(&mut self) -> &mut [u32] {
        &mut self.record_of
    }

    /// Trade every node's position for `records`, one a node, which a
    /// close-up built off to the side, so the graph files each node's record
    /// where `records` does and `records` holds what the graph held.
    pub(super) fn swap_records(&mut self, records: &mut Vec<u32>) {
        debug_assert_eq!(records.len(), self.record_of.len(), "one position a node");
        std::mem::swap(&mut self.record_of, records);
    }

    /// Nodes the reservation `expected_size` declares covers, being what
    /// [`MutableGraph::reserve_declared`] reserves each per-node array for.
    pub(super) fn declared_records(&self, expected_size: usize) -> usize {
        let span = expected_span(self.m, expected_size);
        reserved_records::<T>(self.dim, self.m, span, expected_size)
    }

    /// Slots one layer zero list holds, being the vendored threshold plus the
    /// overflow slot the guarded pop needs.
    #[inline]
    fn base_cap(&self) -> usize {
        2 * self.m + 1
    }

    /// Slots one wide upper list holds, on the same rule.
    #[inline]
    fn upper_cap_full(&self) -> usize {
        self.m + 1
    }

    /// The highest layer one node owns a list at, which is at least its level.
    #[inline]
    fn span(&self, node: u32) -> usize {
        self.upper_span[node as usize] as usize
    }

    /// Which word holds one node's list at one layer, and `None` where the
    /// node owns none there.
    #[inline]
    fn upper_list(&self, node: u32, layer: usize) -> Option<usize> {
        if layer == 0 || layer > self.span(node) {
            return None;
        }
        Some(self.upper_first[node as usize] as usize + layer - 1)
    }

    /// The wide descriptor one word names, or `None` where the word holds the
    /// list itself.
    #[inline]
    fn wide_of(&self, list: usize) -> Option<usize> {
        let word = self.upper_word[list];
        if word & WORD_WIDE != 0 && word != WORD_EMPTY {
            Some((word & !WORD_WIDE) as usize)
        } else {
            None
        }
    }

    /// Nodes the graph holds.
    pub(super) fn nb_points(&self) -> usize {
        self.origin_ids.len()
    }

    /// The distance this graph was built with.
    #[inline]
    pub(super) fn distance(&self) -> &D {
        &self.dist_f
    }

    /// Where the traversal starts.
    #[inline]
    pub(super) fn entry(&self) -> u32 {
        self.entry
    }

    /// The entry node's top level, which is the highest occupied layer.
    #[inline]
    pub(super) fn entry_level(&self) -> u8 {
        self.entry_level
    }

    /// Nodes whose top level is exactly `layer`.
    #[inline]
    pub(super) fn layer_len(&self, layer: usize) -> usize {
        self.layer_counts[layer] as usize
    }

    /// One node's neighbour list at one layer, empty where it has none.
    ///
    /// Named apart from the trait method because the trait is implemented on
    /// [`Bound`] rather than here, and the traversal reaches this through that.
    #[inline]
    pub(super) fn neighbours_at(&self, node: u32, layer: usize) -> &[u32] {
        match self.slice_of(node, layer) {
            Some((at, len, Slab::Base)) => &self.base_targets[at..at + len],
            Some((at, len, Slab::Wide)) => &self.upper_targets[at..at + len],
            Some((at, len, Slab::Inline)) => &self.upper_word[at..at + len],
            None => &[],
        }
    }

    /// Edges the graph holds in its slabs, over every layer. The descent
    /// residue is not counted here; see [`Self::above_level_edges`].
    pub(super) fn nb_edges(&self) -> usize {
        let base: usize = self.base_len.iter().map(|&len| len as usize).sum();
        // The lists a node's own level reaches, and only those. What sits above
        // is `above_level_edges`. Walking the nodes rather than summing the
        // wide lengths is also what keeps an abandoned word run, which
        // `grow_span` leaves behind, out of the count.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the node count, held below 2^31 by append_node and loading_layout"
        )]
        let upper: usize = (0..self.origin_ids.len() as u32)
            .map(|node| {
                (1..=self.levels[node as usize] as usize)
                    .map(|layer| self.list_len(node, layer))
                    .sum::<usize>()
            })
            .sum();
        base + upper
    }

    /// Edges sitting at layers above their owner's level, which the vendored
    /// descent files and the vendored reverse update adds to.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the node count, held below 2^31 by append_node and loading_layout"
    )]
    pub(super) fn above_level_edges(&self) -> usize {
        (0..self.origin_ids.len() as u32)
            .map(|node| {
                let level = self.levels[node as usize] as usize;
                ((level + 1)..=self.span(node))
                    .map(|layer| self.list_len(node, layer))
                    .sum::<usize>()
            })
            .sum()
    }

    /// Upper list words the structure holds, which is what its memory figure
    /// counts. Includes any run `grow_span` abandoned.
    pub(super) fn nb_upper_lists(&self) -> usize {
        self.upper_word.len()
    }

    /// Wide upper lists the structure holds, each with `m + 1` slots.
    pub(super) fn nb_wide_lists(&self) -> usize {
        self.wide_at.len()
    }

    /// Slots the upper target arena holds, allocated rather than filled.
    pub(super) fn upper_slots(&self) -> usize {
        self.upper_targets.len()
    }

    /// The room this graph has for insertions, with nothing admitted yet.
    pub(super) fn room(&self) -> GraphRoom {
        let entry = (!self.origin_ids.is_empty()).then_some(self.entry_level as usize);
        GraphRoom {
            m: self.m,
            entry,
            top: entry,
            held: [
                self.origin_ids.len(),
                self.upper_word.len(),
                self.wide_at.len(),
                self.upper_targets.len(),
            ],
            admitted: [0; 4],
            ceilings: ceilings().each(),
        }
    }

    /// Upper list words by what they hold, as (empty, one entry, wide), for
    /// the memory test. A word `grow_span` left behind is counted as well.
    #[cfg(test)]
    pub(super) fn word_census(&self) -> (usize, usize, usize) {
        let mut out = (0usize, 0usize, 0usize);
        for &word in &self.upper_word {
            if word == WORD_EMPTY {
                out.0 += 1;
            } else if word & WORD_WIDE != 0 {
                out.2 += 1;
            } else {
                out.1 += 1;
            }
        }
        out
    }

    /// Every buffer the graph holds with its capacity, and every scalar, as
    /// plain values, so two graphs can be held to being one graph, buffer for
    /// buffer.
    #[cfg(test)]
    pub(super) fn arrays(&self) -> GraphArrays {
        macro_rules! buffer {
            ($field:ident) => {
                (
                    stringify!($field),
                    self.$field.capacity(),
                    self.$field
                        .iter()
                        .map(|&value| value as u64)
                        .collect::<Vec<u64>>(),
                )
            };
        }
        GraphArrays {
            scalars: vec![
                self.dim as u64,
                self.m as u64,
                self.ef_construction as u64,
                self.level_scale.to_bits(),
                self.entry as u64,
                self.entry_level as u64,
                self.overflows,
                self.saves,
                self.fallbacks,
            ],
            layer_counts: self.layer_counts.to_vec(),
            buffers: vec![
                buffer!(origin_ids),
                buffer!(levels),
                buffer!(record_of),
                buffer!(base_targets),
                buffer!(base_len),
                buffer!(base_in_degree),
                buffer!(upper_first),
                buffer!(upper_span),
                buffer!(upper_word),
                buffer!(wide_at),
                buffer!(wide_len),
                buffer!(wide_in_degree),
                buffer!(upper_targets),
            ],
        }
    }

    /// Values per stored vector.
    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    /// `max_nb_connection`.
    pub(super) fn m(&self) -> usize {
        self.m
    }

    /// Width the insertion traversal runs at.
    pub(super) fn ef_construction(&self) -> usize {
        self.ef_construction
    }

    /// The level generator's scale.
    pub(super) fn level_scale(&self) -> f64 {
        self.level_scale
    }

    /// One node's top level.
    pub(super) fn level(&self, node: u32) -> u8 {
        self.levels[node as usize]
    }

    /// The id one node was inserted under, which is what two structures holding
    /// the same graph agree on where their node indices do not.
    pub(super) fn origin_id_of(&self, node: u32) -> usize {
        self.origin_ids[node as usize]
    }

    /// Every node's origin id, indexed by node.
    pub(super) fn origin_ids(&self) -> &[usize] {
        &self.origin_ids
    }

    /// Where the traversal starts, as (layer, rank), which is what a dump
    /// records.
    pub(super) fn entry_point_id(&self) -> PointId {
        let order = DumpOrder::of(self);
        PointId(self.entry_level, order.rank[self.entry as usize] as i32)
    }

    /// Where every node sits, as a dump names it, in node order.
    ///
    /// The structure's own node order is the order nodes arrived, so this is
    /// the one place the dump's positional identity is readable from outside a
    /// save. It exists so a round trip can be compared on where each point
    /// landed and not only on what each point holds.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the node count, held below 2^31 by append_node and loading_layout"
    )]
    pub(super) fn point_ids(&self) -> Vec<PointId> {
        let order = DumpOrder::of(self);
        (0..self.origin_ids.len() as u32)
            .map(|node| order.point_id(self, node))
            .collect()
    }

    /// The distance from one node to one target, which is what a stored
    /// distance was.
    ///
    /// The kernel is symmetric to the bit, so this is the value the traversal
    /// computed when it found `target` for the query that became `node`, and
    /// the value it computed when it found `node` for the query that became
    /// `target`, whichever way round the edge was filed.
    #[inline]
    fn edge_distance(&self, store: &VectorStore<T>, node: u32, target: u32) -> f32 {
        self.dist_f.eval(store.get(node), store.get(target))
    }

    /// Where one node's list sits, as (first slot, entries, which slab), or
    /// `None` where the node owns no list at that layer.
    #[inline]
    fn slice_of(&self, node: u32, layer: usize) -> Option<(usize, usize, Slab)> {
        if layer == 0 {
            let node = node as usize;
            return Some((
                node * self.base_cap(),
                self.base_len[node] as usize,
                Slab::Base,
            ));
        }
        let list = self.upper_list(node, layer)?;
        let word = self.upper_word[list];
        if word == WORD_EMPTY {
            return Some((list, 0, Slab::Inline));
        }
        if word & WORD_WIDE == 0 {
            return Some((list, 1, Slab::Inline));
        }
        let wide = (word & !WORD_WIDE) as usize;
        Some((
            self.wide_at[wide] as usize,
            self.wide_len[wide] as usize,
            Slab::Wide,
        ))
    }

    // ========================================================================
    // LIST MAINTENANCE
    //
    // What insertion does to a list, as operations on the layout rather than as
    // algorithm. Each of these is the slab form of one line of the vendored
    // insert, and each panics rather than growing where the vendored algorithm
    // cannot reach the state: a list at capacity is the transient the guarded
    // pop works in, and a push past it is a bug rather than a growth event.
    // ========================================================================

    /// Entries in one node's list at one layer, and zero where it owns none.
    #[inline]
    fn list_len(&self, node: u32, layer: usize) -> usize {
        self.slice_of(node, layer).map_or(0, |(_, len, _)| len)
    }

    /// Slots one node's list at one layer holds right now. A list held as one
    /// word holds one, and is promoted on the push that needs a second, so
    /// this is not a function of the layer alone.
    #[inline]
    fn list_cap(&self, node: u32, layer: usize) -> usize {
        match self.slice_of(node, layer) {
            Some((_, _, Slab::Base)) => self.base_cap(),
            Some((_, _, Slab::Wide)) => self.upper_cap_full(),
            Some((_, _, Slab::Inline)) => 1,
            None => 0,
        }
    }

    /// Open one node's upper lists, giving it a word at every layer from one up
    /// to `span`. A layer `wide` names is opened wide and every other is an
    /// empty word, which is all nearly every list above a node's level ever
    /// needs.
    ///
    /// Insertion opens wide every list at or below the new node's level,
    /// because install site 2 fills it wholesale. A load opens wide only the
    /// ones the dump fills, since nothing fills the rest wholesale afterwards
    /// and a word is promoted the first time its owner is named.
    ///
    /// Refused where the run or a wide list it opens would take an arena past
    /// its ceiling, which a load reports as a topology it cannot build. An
    /// insertion opens a node through [`Self::open_node`].
    fn try_open_node(&mut self, span: usize, wide: impl Fn(usize) -> bool) -> Result<(), String> {
        if span == 0 {
            self.upper_first.push(NO_UPPER);
            self.upper_span.push(0);
            return Ok(());
        }
        within(WORDS, self.upper_word.len(), span, ceilings().words)?;
        let first = u32::try_from(self.upper_word.len())
            .expect("the word arena is held within its ceiling, which no u32 offset passes");
        self.upper_first.push(first);
        #[expect(clippy::cast_possible_truncation, reason = "a span, below LAYERS, 16")]
        self.upper_span.push(span as u8);
        for layer in 1..=span {
            let word = if wide(layer) {
                WORD_WIDE | self.try_open_wide()?
            } else {
                WORD_EMPTY
            };
            self.upper_word.push(word);
        }
        Ok(())
    }

    /// [`Self::try_open_node`] for an insertion, which the room it was
    /// admitted under holds within every ceiling.
    fn open_node(&mut self, span: usize, wide: impl Fn(usize) -> bool) {
        self.try_open_node(span, wide).expect(ADMITTED);
    }

    /// Append one wide descriptor with its `m + 1` slots, and hand back its
    /// index, or refuse where the lists or the slots would pass their
    /// ceilings.
    fn try_open_wide(&mut self) -> Result<u32, String> {
        let ceilings = ceilings();
        let cap = self.upper_cap_full();
        within(WIDE_LISTS, self.wide_at.len(), 1, ceilings.wide_lists)?;
        within(SLOTS, self.upper_targets.len(), cap, ceilings.slots)?;
        let wide = u32::try_from(self.wide_at.len())
            .expect("the wide lists are held below their ceiling, which is WORD_WIDE");
        let at = u32::try_from(self.upper_targets.len())
            .expect("the slot arena is held within its ceiling, which no u32 offset passes");
        self.wide_at.push(at);
        self.wide_len.push(0);
        self.wide_in_degree.push(0);
        self.upper_targets.resize(self.upper_targets.len() + cap, 0);
        Ok(wide)
    }

    /// Raise one node's span so that it owns a list at `layer`, or refuse
    /// where its new run would take the words past their ceiling.
    ///
    /// A node's words are consecutive, so extending the run means moving it to
    /// the end of the word arena and leaving the old one behind. A wide list's
    /// slots do not move, because its word names them. This fires only where a
    /// node is named at a layer above its own level, which happens to the point
    /// that was the entry point when a higher one arrived, so it is on the order
    /// of the entry level per graph rather than per node.
    ///
    /// Every node opens a span at least its level, and a span only grows, so
    /// every layer the run grows to is above the node's level and takes an
    /// empty word.
    #[expect(clippy::cast_possible_truncation, reason = "a layer, below LAYERS, 16")]
    fn try_grow_span(&mut self, node: u32, layer: usize) -> Result<(), String> {
        let old_span = self.span(node);
        if layer <= old_span {
            return Ok(());
        }
        assert!(
            layer < LAYERS,
            "a list was asked for at layer {} and a graph carries {} layers",
            layer,
            LAYERS
        );
        let level = self.levels[node as usize] as usize;
        assert!(
            old_span >= level,
            "node {} spans {} layers and its level is {}, and every node opens a span at least \
             its level",
            node,
            old_span,
            level
        );
        within(WORDS, self.upper_word.len(), layer, ceilings().words)?;
        let old_first = self.upper_first[node as usize] as usize;
        let new_first = u32::try_from(self.upper_word.len())
            .expect("the word arena is held within its ceiling, which no u32 offset passes");
        for slot in 0..old_span {
            let word = self.upper_word[old_first + slot];
            self.upper_word.push(word);
        }
        for _ in (old_span + 1)..=layer {
            self.upper_word.push(WORD_EMPTY);
        }
        self.upper_first[node as usize] = new_first;
        self.upper_span[node as usize] = layer as u8;
        Ok(())
    }

    /// [`Self::try_grow_span`] for an insertion, which the room it was
    /// admitted under holds within every ceiling.
    fn grow_span(&mut self, node: u32, layer: usize) {
        self.try_grow_span(node, layer).expect(ADMITTED);
    }

    /// Promote one list held as a word to a wide list, carrying its entry if it
    /// holds one, and hand back the wide descriptor's index, or refuse where
    /// the list would take the lists or the slots past their ceilings.
    ///
    /// This is what a second entry needs and what an inbound counter needs,
    /// since both live on the wide descriptor. It fires for the old entry
    /// points' lists above their level and for nothing else on a build, and
    /// on a load also for an empty list at or below its owner's level that an
    /// entry names.
    fn try_promote(&mut self, list: usize) -> Result<usize, String> {
        let word = self.upper_word[list];
        assert!(
            word & WORD_WIDE == 0 || word == WORD_EMPTY,
            "a list is promoted once"
        );
        let wide = self.try_open_wide()?;
        if word != WORD_EMPTY {
            let at = self.wide_at[wide as usize] as usize;
            self.upper_targets[at] = word;
            self.wide_len[wide as usize] = 1;
        }
        self.upper_word[list] = WORD_WIDE | wide;
        Ok(wide as usize)
    }

    /// [`Self::try_promote`] for an insertion, which the room it was admitted
    /// under holds within every ceiling.
    fn promote(&mut self, list: usize) -> usize {
        self.try_promote(list).expect(ADMITTED)
    }

    /// One entry of one list.
    #[inline]
    fn target_at(&self, node: u32, layer: usize, slot: usize) -> u32 {
        let list = self.neighbours_at(node, layer);
        assert!(
            slot < list.len(),
            "slot {} of a list holding {}",
            slot,
            list.len()
        );
        list[slot]
    }

    /// Lists at `layer` naming `node`, which is what the guarded pop reads.
    ///
    /// A list held as one word has never been counted into, since the first
    /// count promotes it, so its owner's inbound count at that layer is zero.
    #[inline]
    fn in_degree(&self, node: u32, layer: usize) -> u32 {
        if layer == 0 {
            return self.base_in_degree[node as usize];
        }
        match self
            .upper_list(node, layer)
            .and_then(|list| self.wide_of(list))
        {
            Some(wide) => self.wide_in_degree[wide],
            None => 0,
        }
    }

    /// Move one inbound counter, which every edge install and every eviction
    /// does exactly once.
    ///
    /// A node can be named at a layer above its own level, so this opens a list
    /// there rather than assuming one, and promotes a list held as one word,
    /// since the counter lives on the wide descriptor. The vendored counterpart
    /// never has to, since it carries sixteen counters on every point whatever
    /// its level. Refused where the span or the promotion would take an arena
    /// past its ceiling.
    #[inline]
    fn try_bump_in_degree(&mut self, node: u32, layer: usize, delta: i32) -> Result<(), String> {
        let slot = if layer == 0 {
            &mut self.base_in_degree[node as usize]
        } else {
            self.try_grow_span(node, layer)?;
            let list = self
                .upper_list(node, layer)
                .expect("the span was just grown to cover this layer");
            let wide = match self.wide_of(list) {
                Some(wide) => wide,
                None => {
                    assert!(
                        delta > 0,
                        "an inbound counter is lowered only on a list that was raised"
                    );
                    self.try_promote(list)?
                }
            };
            &mut self.wide_in_degree[wide]
        };
        *slot = slot
            .checked_add_signed(delta)
            .expect("an inbound counter is moved once per edge installed or evicted");
        Ok(())
    }

    /// [`Self::try_bump_in_degree`] for an insertion, which the room it was
    /// admitted under holds within every ceiling.
    #[inline]
    fn bump_in_degree(&mut self, node: u32, layer: usize, delta: i32) {
        self.try_bump_in_degree(node, layer, delta).expect(ADMITTED);
    }

    /// Whether one list already names a node, which the reverse update asks
    /// before it pushes.
    fn list_names(&self, node: u32, layer: usize, target: u32) -> bool {
        self.neighbours_at(node, layer).contains(&target)
    }

    /// Replace one list wholesale, which is what install site 2 does.
    ///
    /// Site 2 writes at or below the new node's level, where every list was
    /// opened wide, so a list held as one word is refused here rather than
    /// promoted; the loader promotes before it writes.
    fn write_list(&mut self, node: u32, layer: usize, targets: &[u32]) {
        let (at, _, slab) = match self.slice_of(node, layer) {
            Some(found) => found,
            None => panic!("node {} owns no list at layer {}", node, layer),
        };
        let cap = self.list_cap(node, layer);
        assert!(
            targets.len() <= cap,
            "a list at layer {} holds {} slots and {} entries were selected",
            layer,
            cap,
            targets.len()
        );
        match slab {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Base => {
                self.base_targets[at..at + targets.len()].copy_from_slice(targets);
                self.base_len[node as usize] = targets.len() as u16;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Wide => {
                self.upper_targets[at..at + targets.len()].copy_from_slice(targets);
                let list = self
                    .upper_list(node, layer)
                    .expect("the slice was found through this list");
                let wide = self.wide_of(list).expect("the slab is wide");
                self.wide_len[wide] = targets.len() as u16;
            }
            Slab::Inline => panic!(
                "a list at layer {} is held as one word and is not written wholesale",
                layer
            ),
        }
    }

    /// Install one list the dump carried, in whichever form its layer and its
    /// owner's level give it.
    ///
    /// The caller has checked the length against the cap of the layer. A list
    /// above the owner's level holding one entry is the word itself, and one
    /// holding more is promoted first, which is the state a built graph holds
    /// an old entry point's list in. Refused where the promotion would take
    /// the lists or the slots past their ceilings.
    fn install_loaded_list(
        &mut self,
        node: u32,
        layer: usize,
        targets: &[u32],
    ) -> Result<(), String> {
        if layer > 0 {
            let list = self
                .upper_list(node, layer)
                .expect("the span was opened to cover every layer the point carries a list at");
            if self.wide_of(list).is_none() {
                if targets.len() == 1 {
                    self.upper_word[list] = targets[0];
                    return Ok(());
                }
                self.try_promote(list)?;
            }
        }
        self.write_list(node, layer, targets);
        Ok(())
    }

    /// Append one edge to one list, which is what the reverse update and the
    /// descent do.
    ///
    /// The entry lands at the end of the list, which is where the vendored
    /// push put it; [`Self::place_last`] then moves it to where the order has
    /// it. A list held as one word takes its first entry in the word and is
    /// promoted for its second.
    fn push_edge(&mut self, node: u32, layer: usize, target: u32) {
        self.grow_span(node, layer);
        let (at, len, slab) = match self.slice_of(node, layer) {
            Some(found) => found,
            None => panic!("node {} owns no list at layer {}", node, layer),
        };
        match slab {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Base => {
                assert!(
                    len < self.base_cap(),
                    "a layer zero list already holds its {} slots, which the vendored \
                     reverse update cannot reach because it shrinks whenever it exceeds \
                     the threshold",
                    self.base_cap()
                );
                self.base_targets[at + len] = target;
                self.base_len[node as usize] = (len + 1) as u16;
            }
            Slab::Inline => {
                if len == 0 {
                    self.upper_word[at] = target;
                } else {
                    let wide = self.promote(at);
                    let slot = self.wide_at[wide] as usize + 1;
                    self.upper_targets[slot] = target;
                    self.wide_len[wide] = 2;
                }
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Wide => {
                let cap = self.upper_cap_full();
                assert!(
                    len < cap,
                    "a list at layer {} already holds its {} slots, which the vendored reverse \
                     update cannot reach because it shrinks whenever it exceeds the threshold",
                    layer,
                    cap
                );
                self.upper_targets[at + len] = target;
                let list = self
                    .upper_list(node, layer)
                    .expect("the slice was found through this list");
                let wide = self.wide_of(list).expect("the slab is wide");
                self.wide_len[wide] = (len + 1) as u16;
            }
        }
    }

    /// Move the entry a push just appended to where the list's order has it,
    /// which is what the vendored sort after every reverse push did.
    ///
    /// Every list is ordered by the distance from its owner to each target
    /// whenever no push is in flight: install site 2 writes a list phase one
    /// sorted, the descent writes one entry, the loader installs a version 2
    /// list as written and orders a version 1 list by its stored distances,
    /// and an eviction shifts entries without reordering them. So
    /// the entries before the last are in order and the last is the one whose
    /// place is not known. A binary search over the ordered entries finds it,
    /// evaluating the distance to each entry it probes and to nothing else,
    /// and the rotation moves the last entry there.
    ///
    /// `dist` is the distance the traversal computed between the new point and
    /// this list's owner, which is the distance from the owner to the new
    /// point, since the kernel is symmetric. The entry goes after every entry
    /// at that distance or nearer, which is where a stable sort put it as the
    /// last element of its input, so two targets at an equal distance keep the
    /// order they were filed in. `dist` is a number, since the traversal kept
    /// it, and a distance to an entry that is not a number orders that entry
    /// as the farthest, as a traversal orders it.
    ///
    /// This runs once per reverse link per layer, which is the hottest list
    /// operation in the insert. Every distance it evaluates comes from the
    /// scorer of `path`.
    fn place_last<P: Path<T, D>>(
        &mut self,
        path: P,
        node: u32,
        layer: usize,
        store: &VectorStore<T>,
        dist: f32,
    ) {
        assert!(!dist.is_nan(), "got a NaN in a distance");
        let (at, len, slab) = match self.slice_of(node, layer) {
            Some(found) => found,
            None => panic!("node {} owns no list at layer {}", node, layer),
        };
        if len < 2 {
            return;
        }
        let owner = store.get(node);
        let dist_f = path.scorer(&self.dist_f);
        let ordered = &self.neighbours_at(node, layer)[..len - 1];
        let place = ordered.partition_point(|&target| {
            let d = farthest_if_nan(dist_f.eval(owner, store.get(target)));
            d <= dist
        });
        let targets = match slab {
            Slab::Base => &mut self.base_targets[at..at + len],
            Slab::Wide => &mut self.upper_targets[at..at + len],
            Slab::Inline => unreachable!("a list held as one word holds at most one entry"),
        };
        targets[place..].rotate_right(1);
    }

    /// Take one entry out of one list, shifting the rest down, and hand back
    /// the node it named. `Vec::remove` over the slab.
    ///
    /// Only a list that overflowed is evicted from, and a list held as one
    /// word cannot overflow, so the slab here is base or wide.
    fn remove_edge_at(&mut self, node: u32, layer: usize, slot: usize) -> u32 {
        let (at, len, slab) = match self.slice_of(node, layer) {
            Some(found) => found,
            None => panic!("node {} owns no list at layer {}", node, layer),
        };
        assert!(slot < len, "slot {} of a list holding {}", slot, len);
        match slab {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Base => {
                let removed = self.base_targets[at + slot];
                self.base_targets
                    .copy_within(at + slot + 1..at + len, at + slot);
                self.base_len[node as usize] = (len - 1) as u16;
                removed
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a list's length, at most 2m + 1 slots, 513 at the largest m"
            )]
            Slab::Wide => {
                let removed = self.upper_targets[at + slot];
                self.upper_targets
                    .copy_within(at + slot + 1..at + len, at + slot);
                let list = self
                    .upper_list(node, layer)
                    .expect("the slice was found through this list");
                let wide = self.wide_of(list).expect("the slab is wide");
                self.wide_len[wide] = (len - 1) as u16;
                removed
            }
            Slab::Inline => panic!(
                "a list at layer {} is held as one word, which cannot overflow and is \
                 not evicted from",
                layer
            ),
        }
    }

    /// Append one node with its vector, its level and the lists the descent
    /// left above that level, and hand back the index it took.
    ///
    /// This is the vendored `generate_new_point`: it files the point in its
    /// layer and gives it empty lists, and it runs before any edge is chosen.
    /// The regions that grow do so here and nowhere else on the ordinary path.
    /// The per node arrays and the layer zero slab take one entry and
    /// `2 * m + 1` slots. The node's upper lists are opened at the same moment,
    /// from layer one up to its span, so they stay consecutive and no later node
    /// disturbs them.
    ///
    /// The span is the higher of the level and the highest layer the descent
    /// filed an edge at, which is the entry level for almost every node. Later
    /// growth past it is possible and rare; see [`Self::grow_span`].
    fn append_node(
        &mut self,
        store: &mut VectorStore<T>,
        data: &[T],
        origin_id: usize,
        position: u32,
        level: usize,
        above: &[(u8, u32)],
    ) -> u32 {
        assert_eq!(
            data.len(),
            self.dim,
            "a point of {} values was offered to a graph of {}",
            data.len(),
            self.dim
        );
        assert!(
            level < LAYERS,
            "a level of {} was drawn and a graph carries {} layers",
            level,
            LAYERS
        );
        within(NODES, self.origin_ids.len(), 1, ceilings().nodes).expect(ADMITTED);
        let node = u32::try_from(self.origin_ids.len())
            .expect("the nodes are held below their ceiling, which is WORD_WIDE");

        debug_assert_eq!(
            store.len(),
            self.origin_ids.len(),
            "the store is addressed by node index, so it holds one vector per node"
        );
        self.origin_ids.push(origin_id);
        #[expect(clippy::cast_possible_truncation, reason = "a level, below LAYERS, 16")]
        self.levels.push(level as u8);
        self.record_of.push(position);
        store.push(data);
        self.base_len.push(0);
        self.base_in_degree.push(0);
        self.base_targets
            .resize(self.base_targets.len() + self.base_cap(), 0);

        let mut span = level;
        for &(layer, _) in above {
            span = span.max(layer as usize);
        }
        self.open_node(span, |layer| layer <= level);

        for &(layer, target) in above {
            self.push_edge(node, layer as usize, target);
        }

        self.layer_counts[level] += 1;
        node
    }

    /// Move the traversal's starting point, which insertion does when it draws
    /// a level above every level drawn before it.
    #[expect(clippy::cast_possible_truncation, reason = "a level, below LAYERS, 16")]
    fn set_entry(&mut self, node: u32, level: usize) {
        self.entry = node;
        self.entry_level = level as u8;
    }

    /// Record one overflow event and what the guard did with it.
    fn note_overflow(&mut self, victim: Option<usize>, farthest: usize) {
        self.overflows += 1;
        match victim {
            Some(slot) if slot != farthest => self.saves += 1,
            Some(_) => {}
            None => self.fallbacks += 1,
        }
    }

    /// The overflow pop counters, as (overflows, saves, fallbacks). The same
    /// three the vendored crate reported, so a fixture can be checked for
    /// actually reaching the guard rather than assumed to.
    pub(super) fn guard_stats(&self) -> (u64, u64, u64) {
        (self.overflows, self.saves, self.fallbacks)
    }

    /// One node's adjacency by layer, as the vendored `get_neighborhood_id`
    /// reports the same point's: every layer the structure carries, each entry
    /// naming the id its target was inserted under and the distance from the
    /// node to it, recomputed. The descent residue sits at the layer it was
    /// filed at, which is where the vendored point carries it too.
    ///
    /// This is the shape two builds are compared in. It resolves targets to
    /// origin ids rather than to node indices, because two structures may
    /// number their nodes differently and the id is what both agree on.
    pub(super) fn neighbourhood_ids(
        &self,
        store: &VectorStore<T>,
        node: u32,
    ) -> Vec<Vec<(usize, f32)>> {
        let mut out = vec![Vec::new(); LAYERS];
        for (layer, list) in out.iter_mut().enumerate().take(self.span(node) + 1) {
            for &target in self.neighbours_at(node, layer) {
                list.push((
                    self.origin_ids[target as usize],
                    self.edge_distance(store, node, target),
                ));
            }
        }
        out
    }

    /// Lists at `layer` naming `node`, counted from the adjacency rather than
    /// read from the counters, so a test can hold the graph itself to the
    /// property and stay meaningful if the counters are ever wrong.
    pub(super) fn counted_in_degree(&self, layer: usize) -> Vec<u32> {
        let mut counts = vec![0u32; self.origin_ids.len()];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the node count, held below 2^31 by append_node and loading_layout"
        )]
        for node in 0..self.origin_ids.len() as u32 {
            for &target in self.neighbours_at(node, layer) {
                counts[target as usize] += 1;
            }
        }
        counts
    }

    /// Whether the graph holds its own structure, with the first rule it
    /// breaks where it does not, read against `store`, the rows it scores.
    ///
    /// The rules every insertion and every load leave, whatever the records.
    /// Every list holds at most its layer's threshold, `2m` at layer zero and
    /// `m` above, since the overflow slot is filled and emptied within one
    /// push. No list names its owner, a node twice, or a node the graph does
    /// not hold. Every list is in order of the distance from its owner to
    /// each target, ties in either order. Every node owns a list at each
    /// layer up to its level. The layer table counts the nodes at each
    /// level. The entry is a node at the highest level, which the graph
    /// records as the entry's. Every inbound counter equals the lists at its
    /// layer naming its node, so a node a list names at a layer owns a
    /// promoted list there. A node may own lists above its level and be named
    /// above it, which the descent and the reverse update leave, so no rule
    /// ties a target's level to the layer it is named at.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn structure_holds(&self, store: &VectorStore<T>) -> Result<(), String> {
        let count = u32::try_from(self.origin_ids.len())
            .map_err(|_| "the graph holds more nodes than a u32 numbers".to_string())?;
        let mut at_level = [0u32; LAYERS];
        let mut highest = 0u8;
        for node in 0..count {
            let level = self.levels[node as usize];
            at_level[usize::from(level)] += 1;
            highest = highest.max(level);
            let span = self.span(node);
            if span < usize::from(level) {
                return Err(format!(
                    "node {node} is at level {level} and owns lists to layer {span}"
                ));
            }
            let owner = store.get(node);
            for layer in 0..=span {
                let list = self.neighbours_at(node, layer);
                let threshold = if layer == 0 { 2 * self.m } else { self.m };
                if list.len() > threshold {
                    return Err(format!(
                        "node {node} holds {} entries at layer {layer}, and its threshold is \
                         {threshold}",
                        list.len()
                    ));
                }
                let mut nearer: Option<f32> = None;
                for (slot, &target) in list.iter().enumerate() {
                    if target >= count {
                        return Err(format!(
                            "node {node} names node {target} at layer {layer}, and the graph \
                             holds {count}"
                        ));
                    }
                    if target == node {
                        return Err(format!("node {node} names itself at layer {layer}"));
                    }
                    if list[..slot].contains(&target) {
                        return Err(format!(
                            "node {node} names node {target} twice at layer {layer}"
                        ));
                    }
                    let distance = self.dist_f.eval(owner, store.get(target));
                    if distance.is_nan() {
                        return Err(format!(
                            "node {node} is at a NaN distance from node {target} at layer {layer}"
                        ));
                    }
                    if let Some(previous) = nearer.filter(|&previous| distance < previous) {
                        return Err(format!(
                            "node {node} holds node {target} at {distance} after an entry at \
                             {previous} at layer {layer}"
                        ));
                    }
                    nearer = Some(distance);
                }
            }
        }
        if self.layer_counts != at_level {
            return Err(format!(
                "the layer table holds {:?} and the levels count {:?}",
                self.layer_counts, at_level
            ));
        }
        if count > 0
            && (self.entry >= count
                || self.levels[self.entry as usize] != self.entry_level
                || self.entry_level != highest)
        {
            return Err(format!(
                "the entry is node {} at recorded level {}, and the highest level is {highest}",
                self.entry, self.entry_level
            ));
        }
        for layer in 0..LAYERS {
            let counted = self.counted_in_degree(layer);
            for node in 0..count {
                let (named, held) = (counted[node as usize], self.in_degree(node, layer));
                if held != named {
                    return Err(format!(
                        "node {node} is named by {named} lists at layer {layer} and its counter \
                         holds {held}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Every inbound counter the graph holds that is above zero, keyed by the
    /// origin id of the node it counts into and the layer, so a test can hold
    /// two graphs that number their nodes differently to the same counts, and
    /// either to what [`Self::counted_in_degree`] counts from the lists.
    #[cfg(test)]
    pub(super) fn in_degrees(&self) -> std::collections::BTreeMap<(usize, usize), u32> {
        let mut out = std::collections::BTreeMap::new();
        for node in 0..self.origin_ids.len() as u32 {
            for layer in 0..=self.span(node) {
                let count = self.in_degree(node, layer);
                if count > 0 {
                    out.insert((self.origin_ids[node as usize], layer), count);
                }
            }
        }
        out
    }

    /// Return every buffer's spare capacity to the allocator.
    ///
    /// A graph built by insertion grows its arenas geometrically from whatever
    /// [`MutableGraph::new`] reserved, so the last growth leaves the largest of
    /// them holding close to twice what it uses. A graph produced by
    /// [`MutableGraph::from_loaded`] has no such slack, because the node count
    /// is known before the first write, which is why the same index measures
    /// smaller after a save and load round trip than it did when it was built.
    ///
    /// Thirteen reallocations, one per buffer, each copying the live bytes. No
    /// node is touched, no edge is read and no distance is evaluated, so the
    /// topology after this call is the topology before it and every search
    /// returns exactly what it returned.
    ///
    /// **The graph stays mutable.** Every buffer is a `Vec` and a push past a
    /// full `Vec` grows it, so the next insertion after this reallocates the
    /// per node arenas once and then proceeds as before. Shrinking a graph that
    /// is still being built therefore trades that one regrowth for the memory,
    /// which is the caller's decision and is why nothing here is automatic.
    ///
    /// Returns the bytes released, being the drop in
    /// [`MutableGraph::memory_bytes`].
    pub(super) fn shrink_to_fit(&mut self) -> usize {
        let before = self.memory_bytes();
        self.origin_ids.shrink_to_fit();
        self.levels.shrink_to_fit();
        self.record_of.shrink_to_fit();
        self.base_targets.shrink_to_fit();
        self.base_len.shrink_to_fit();
        self.base_in_degree.shrink_to_fit();
        self.upper_first.shrink_to_fit();
        self.upper_span.shrink_to_fit();
        self.upper_word.shrink_to_fit();
        self.wide_at.shrink_to_fit();
        self.wide_len.shrink_to_fit();
        self.wide_in_degree.shrink_to_fit();
        self.upper_targets.shrink_to_fit();
        before.saturating_sub(self.memory_bytes())
    }

    /// Bytes the structure has asked the allocator for.
    ///
    /// Exact rather than sampled: every buffer's capacity is known and there
    /// is no per-node or per-edge allocation to estimate. What the figure does
    /// not see is how much of that capacity has been written, which is
    /// [`MutableGraph::reserved_bytes`].
    pub(super) fn memory_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        total += self.origin_ids.capacity() * std::mem::size_of::<usize>();
        total += self.levels.capacity();
        total += self.record_of.capacity() * std::mem::size_of::<u32>();
        total += self.base_targets.capacity() * std::mem::size_of::<u32>();
        total += self.base_len.capacity() * std::mem::size_of::<u16>();
        total += self.base_in_degree.capacity() * std::mem::size_of::<u32>();
        total += self.upper_first.capacity() * std::mem::size_of::<u32>();
        total += self.upper_span.capacity();
        total += self.upper_word.capacity() * std::mem::size_of::<u32>();
        total += self.wide_at.capacity() * std::mem::size_of::<u32>();
        total += self.wide_len.capacity() * std::mem::size_of::<u16>();
        total += self.wide_in_degree.capacity() * std::mem::size_of::<u32>();
        total += self.upper_targets.capacity() * std::mem::size_of::<u32>();
        total
    }

    /// Bytes of that request no node has been written into.
    ///
    /// The same thirteen buffers priced at the gap between their capacity and
    /// their length, plus nothing for the struct itself, which is written in
    /// full the moment it exists. A graph built by insertion grows its arenas
    /// geometrically past whatever the creation-time reservation held, so this
    /// is the slack of the last growth of each of them, and it is exactly what
    /// [`MutableGraph::shrink_to_fit`] returns to the allocator.
    ///
    /// It is committed rather than resident. A page a `Vec` reserved and never
    /// wrote is charged against the pagefile and is not in the working set,
    /// which is why the figure is reported beside the request rather than
    /// subtracted from it.
    pub(super) fn reserved_bytes(&self) -> usize {
        fn spare<T>(v: &[T], capacity: usize) -> usize {
            capacity.saturating_sub(v.len()) * std::mem::size_of::<T>()
        }
        let mut total = 0;
        total += spare(&self.origin_ids, self.origin_ids.capacity());
        total += spare(&self.levels, self.levels.capacity());
        total += spare(&self.record_of, self.record_of.capacity());
        total += spare(&self.base_targets, self.base_targets.capacity());
        total += spare(&self.base_len, self.base_len.capacity());
        total += spare(&self.base_in_degree, self.base_in_degree.capacity());
        total += spare(&self.upper_first, self.upper_first.capacity());
        total += spare(&self.upper_span, self.upper_span.capacity());
        total += spare(&self.upper_word, self.upper_word.capacity());
        total += spare(&self.wide_at, self.wide_at.capacity());
        total += spare(&self.wide_len, self.wide_len.capacity());
        total += spare(&self.wide_in_degree, self.wide_in_degree.capacity());
        total += spare(&self.upper_targets, self.upper_targets.capacity());
        total
    }

    /// Search the graph, which is [`traverse::search`] over this layout, under
    /// a predicate with the size test and with no predicate without it. See
    /// [`traverse::search_layer`].
    pub(super) fn search<F>(
        &self,
        store: &VectorStore<T>,
        data: &[T],
        knbn: usize,
        ef_arg: usize,
        filter: Option<&F>,
    ) -> Vec<GraphHit>
    where
        F: Fn(&usize) -> bool,
    {
        match filter {
            None => self.search_with::<Held, fn(&usize) -> bool, false>(
                Held, store, data, knbn, ef_arg, None,
            ),
            Some(admits) => {
                self.search_with::<Held, F, true>(Held, store, data, knbn, ef_arg, Some(admits))
            }
        }
    }

    /// Search the graph, which is [`traverse::search`] over this layout, in
    /// the instance `UNTIL_FULL` names, with every distance evaluated on
    /// `path`.
    ///
    /// The empty case is answered here rather than in the traversal, which has
    /// no early return for it because neither loading constructor accepts a
    /// graph of no points. [`Self::new`] does, since a graph being built by
    /// insertion starts empty, and the vendored `search_filter` answers the same
    /// question the same way.
    ///
    /// Never inlined, so the traversal of each distance, each path and each
    /// predicate is compiled alone and shares no registers and no stack
    /// frame with another.
    #[inline(never)]
    pub(super) fn search_with<P, F, const UNTIL_FULL: bool>(
        &self,
        path: P,
        store: &VectorStore<T>,
        data: &[T],
        knbn: usize,
        ef_arg: usize,
        filter: Option<&F>,
    ) -> Vec<GraphHit>
    where
        P: Path<T, D>,
        F: Fn(&usize) -> bool,
    {
        if self.origin_ids.is_empty() {
            return Vec::new();
        }
        traverse::search::<_, F, UNTIL_FULL>(&self.bound(path, store), data, knbn, ef_arg, filter)
    }

    /// This graph with its store and the path its distances are evaluated
    /// on, which is what a traversal reads.
    #[inline]
    pub(in crate::graph) fn bound<'a, P: Path<T, D>>(
        &'a self,
        path: P,
        store: &'a VectorStore<T>,
    ) -> Bound<'a, T, D, P> {
        Bound {
            graph: self,
            store,
            path,
        }
    }

    /// One node's lists as a version 2 dump records them, being every list
    /// from layer zero up to the highest layer the node owns one at, each
    /// target as its index in the dump's node order, in the order the list
    /// holds it.
    ///
    /// Empty lists in the middle are kept, because a node can carry residue at
    /// a layer above one it carries nothing at, and the file records lists by
    /// position. Trailing empty lists are the writer's to leave out.
    fn lists_into(&self, node: u32, order: &DumpOrder, out: &mut Vec<Vec<u32>>) {
        for list in out.iter_mut() {
            list.clear();
        }
        while out.len() < LAYERS {
            out.push(Vec::new());
        }
        let lists = self.span(node) + 1;
        for (layer, list) in out.iter_mut().enumerate().take(lists) {
            list.extend(
                self.neighbours_at(node, layer)
                    .iter()
                    .map(|&target| order.node_index(self, target)),
            );
        }
    }

    /// One node's adjacency as a version 1 dump records it, being every list
    /// from layer zero up to the highest layer the node carries anything at,
    /// each edge carrying the distance from the node to its target,
    /// recomputed. Empty lists in the middle are kept and trailing empty lists
    /// are the writer's to leave out.
    #[cfg(any(test, feature = "test-support"))]
    fn neighbourhood_into(
        &self,
        node: u32,
        order: &DumpOrder,
        store: &VectorStore<T>,
        out: &mut Vec<Vec<LoadedEdge>>,
    ) {
        for list in out.iter_mut() {
            list.clear();
        }
        while out.len() < LAYERS {
            out.push(Vec::new());
        }
        let lists = self.span(node) + 1;
        for (layer, list) in out.iter_mut().enumerate().take(lists) {
            let targets = self.neighbours_at(node, layer);
            list.reserve(targets.len());
            for &target in targets {
                list.push(LoadedEdge {
                    target: order.point_id(self, target),
                    distance: self.edge_distance(store, node, target),
                });
            }
        }
    }
}

/// The graph together with the store it is addressed against.
///
/// The graph holds links, levels and origin ids and no vectors at all, so a
/// traversal needs both. This pairs them for the length of one operation, which
/// is the whole of what design B costs at a distance evaluation: one load of
/// the store's base pointer, which the optimiser hoists out of the neighbour
/// loop, and then the same multiply and slice the arena used.
pub(in crate::graph) struct Bound<'a, T, D, P> {
    pub(in crate::graph) graph: &'a MutableGraph<T, D>,
    pub(in crate::graph) store: &'a VectorStore<T>,
    /// The path the traversal's distances are evaluated on.
    pub(in crate::graph) path: P,
}

impl<'a, T, D, P> Topology for Bound<'a, T, D, P>
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
    P: Path<T, D>,
{
    type Elem = T;
    type Dist = P::Scorer<'a>;

    #[inline]
    fn distance(&self) -> P::Scorer<'a> {
        self.path.scorer(self.graph.distance())
    }

    fn nb_points(&self) -> usize {
        self.graph.nb_points()
    }

    fn entry(&self) -> u32 {
        self.graph.entry()
    }

    fn entry_level(&self) -> u8 {
        self.graph.entry_level()
    }

    #[inline]
    fn layer_len(&self, layer: usize) -> usize {
        self.graph.layer_len(layer)
    }

    #[inline]
    fn vector(&self, node: u32) -> &[T] {
        self.store.get(node)
    }

    #[inline]
    fn position(&self, node: u32) -> usize {
        self.graph.record_of[node as usize] as usize
    }

    /// The neighbour list of one node at one layer.
    ///
    /// The whole list, at every layer the node owns one at, which is what the
    /// vendored `Point::neighbours[layer]` returns. That includes the layers
    /// above the node's own level.
    ///
    /// An earlier layout dropped those edges from the read-only form and held
    /// them out of this accessor, on the reasoning that no traversal reaches a
    /// node at a layer above its level. That reasoning has a hole, which
    /// porting the insert found: `search_layer` seeds its result heap with
    /// the point it was entered at whatever that point's level, so a point below
    /// the layer can enter a list there and be reached from it afterwards. The
    /// insertion traversal reads these lists on the vendored path, so it has to
    /// read them here.
    #[inline]
    fn neighbours(&self, node: u32, layer: usize) -> &[u32] {
        self.graph.neighbours_at(node, layer)
    }
}

/// The dump's (layer, rank) identity for every node, recovered in one pass.
///
/// The structure's own node order is the order nodes arrived, which after any
/// insertion is not layer major. A dump is written layer major, so a save needs
/// each node's rank within its own layer and each layer's members in rank
/// order. Both come from one counting sort over the levels, which is stable, so
/// a graph loaded from a dump and written straight back out reproduces the
/// order it arrived in.
pub(super) struct DumpOrder {
    /// Nodes grouped by level, in node order within a level.
    by_layer: Vec<u32>,
    /// Where each layer's run starts in [`Self::by_layer`], with a sentinel.
    offsets: [u32; LAYERS + 1],
    /// Each node's rank within its own layer.
    rank: Vec<u32>,
}

impl DumpOrder {
    pub(super) fn of<T, D>(graph: &MutableGraph<T, D>) -> Self
    where
        T: Clone + Send + Sync,
        D: Distance<T> + Send + Sync,
    {
        let mut offsets = [0u32; LAYERS + 1];
        for layer in 0..LAYERS {
            offsets[layer + 1] = offsets[layer] + graph.layer_counts[layer];
        }
        let mut cursor = offsets;
        let mut by_layer = vec![0u32; graph.origin_ids.len()];
        let mut rank = vec![0u32; graph.origin_ids.len()];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a node index, held below 2^31 by append_node and loading_layout"
        )]
        for (node, &level) in graph.levels.iter().enumerate() {
            let level = level as usize;
            let at = cursor[level];
            by_layer[at as usize] = node as u32;
            rank[node] = at - offsets[level];
            cursor[level] = at + 1;
        }
        DumpOrder {
            by_layer,
            offsets,
            rank,
        }
    }

    /// Where one node sits, as its layer and its rank within that layer.
    fn point_id<T, D>(&self, graph: &MutableGraph<T, D>, node: u32) -> PointId
    where
        T: Clone + Send + Sync,
        D: Distance<T> + Send + Sync,
    {
        PointId(graph.levels[node as usize], self.rank[node as usize] as i32)
    }

    /// One node's index in the dump's layer then rank order, which is how a
    /// version 2 dump names it.
    fn node_index<T, D>(&self, graph: &MutableGraph<T, D>, node: u32) -> u32
    where
        T: Clone + Send + Sync,
        D: Distance<T> + Send + Sync,
    {
        self.offsets[graph.levels[node as usize] as usize] + self.rank[node as usize]
    }

    /// The nodes of one layer, in rank order.
    fn layer(&self, layer: usize) -> &[u32] {
        &self.by_layer[self.offsets[layer] as usize..self.offsets[layer + 1] as usize]
    }
}

/// The mutable graph seen as something a dump can be written from.
///
/// Holding the order alongside the graph means the three passes the writer
/// makes share one counting sort rather than repeating it.
pub(super) struct DumpView<'a, T, D> {
    graph: &'a MutableGraph<T, D>,
    store: &'a VectorStore<T>,
    order: DumpOrder,
}

impl<T, D> MutableGraph<T, D>
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
{
    /// This graph as a dump source.
    pub(super) fn dump_view<'a>(&'a self, store: &'a VectorStore<T>) -> DumpView<'a, T, D> {
        DumpView {
            order: DumpOrder::of(self),
            graph: self,
            store,
        }
    }
}

impl<T, D> super::dump::DumpSource<T> for DumpView<'_, T, D>
where
    T: Clone + Send + Sync,
    D: Distance<T> + Send + Sync,
{
    fn nb_point(&self) -> usize {
        self.graph.origin_ids.len()
    }

    fn entry(&self) -> Option<PointId> {
        if self.graph.origin_ids.is_empty() {
            return None;
        }
        Some(PointId(
            self.graph.entry_level,
            self.order.rank[self.graph.entry as usize] as i32,
        ))
    }

    fn layer_nb_point(&self, layer: usize) -> usize {
        self.graph.layer_counts[layer] as usize
    }

    fn dimension(&self) -> usize {
        self.graph.dim
    }

    fn max_nb_connection(&self) -> usize {
        self.graph.m
    }

    fn ef_construction(&self) -> usize {
        self.graph.ef_construction
    }

    fn level_scale(&self) -> f64 {
        self.graph.level_scale
    }

    fn each_origin_id(
        &self,
        layer: usize,
        f: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<(), String> {
        for &node in self.order.layer(layer) {
            f(self.graph.origin_ids[node as usize])?;
        }
        Ok(())
    }

    fn each_lists(&self, layer: usize, f: EachLists<'_>) -> Result<(), String> {
        let mut scratch: Vec<Vec<u32>> = Vec::new();
        for &node in self.order.layer(layer) {
            self.graph.lists_into(node, &self.order, &mut scratch);
            f(&scratch)?;
        }
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    fn each_neighbourhood(&self, layer: usize, f: EachNeighbourhood<'_>) -> Result<(), String> {
        let mut scratch: Vec<Vec<LoadedEdge>> = Vec::new();
        for &node in self.order.layer(layer) {
            self.graph
                .neighbourhood_into(node, &self.order, self.store, &mut scratch);
            f(&scratch)?;
        }
        Ok(())
    }

    fn each_vector(
        &self,
        layer: usize,
        f: &mut dyn FnMut(&[T]) -> Result<(), String>,
    ) -> Result<(), String> {
        for &node in self.order.layer(layer) {
            f(self.store.get(node))?;
        }
        Ok(())
    }
}

/// Check one edge against the layer table and hand back its node index.
///
/// The same three rules `Hnsw::from_loaded_points` applies to every edge: a
/// finite distance, a target layer the graph carries, and a target rank the
/// layer holds. Applied to every edge whatever layer its list sits at.
fn edge_target(edge: &LoadedEdge, layer_offsets: &[u32; LAYERS + 1]) -> Result<u32, String> {
    if !edge.distance.is_finite() {
        return Err(format!("an edge carries a distance of {}", edge.distance));
    }
    let target_layer = edge.target.0 as usize;
    if target_layer >= LAYERS {
        return Err(format!(
            "an edge names a target at layer {} and the graph carries {}",
            target_layer, LAYERS
        ));
    }
    let span = layer_offsets[target_layer + 1] - layer_offsets[target_layer];
    if edge.target.1 < 0 || edge.target.1 as u32 >= span {
        return Err(format!(
            "an edge names rank {} of layer {} and that layer holds {} points",
            edge.target.1, target_layer, span
        ));
    }
    Ok(layer_offsets[target_layer] + edge.target.1 as u32)
}

/// A refusal of [`MutableGraph::from_adjacency`], with the origin ids and the
/// positions it was handed, so a reader still holds what its rows are filed
/// by.
pub(super) struct NotBuilt {
    pub(super) reason: String,
    pub(super) origin_ids: Vec<usize>,
    pub(super) record_of: Vec<u32>,
}

/// The rules both loading constructors apply before anything is sized, and
/// what they give: each layer's node count, where each layer's run starts in
/// node order with a sentinel after the last, and the node count.
///
/// A rank is an `i32` in a dump, and a graph holds no more nodes than its
/// ceiling, which keeps every node index below [`WORD_WIDE`], so a layer table
/// past either is refused here rather than wrapped later.
fn loading_layout(
    layer_counts_in: &[usize],
    m: usize,
    level_scale: f64,
) -> Result<([u32; LAYERS], [u32; LAYERS + 1], usize), String> {
    let nb_layer = layer_counts_in.len();
    if nb_layer == 0 || nb_layer > LAYERS {
        return Err(format!(
            "a graph carries between 1 and {} layers and this one carries {}",
            LAYERS, nb_layer
        ));
    }
    if m == 0 || m > 256 {
        return Err(format!(
            "max_nb_connection is between 1 and 256 and this graph declares {}",
            m
        ));
    }
    if !level_scale.is_finite() || level_scale <= 0. {
        return Err(format!(
            "the level scale is a positive finite number and this graph declares {}",
            level_scale
        ));
    }

    let mut layer_counts = [0u32; LAYERS];
    let mut layer_offsets = [0u32; LAYERS + 1];
    let mut nb_point: usize = 0;
    for (layer, &count) in layer_counts_in.iter().enumerate() {
        if count > i32::MAX as usize {
            return Err(format!(
                "layer {} holds {} points and a rank is an i32",
                layer, count
            ));
        }
        nb_point += count;
    }
    if nb_point == 0 {
        return Err("a graph holding no points has no entry point".to_string());
    }
    within(NODES, 0, nb_point, ceilings().nodes)?;
    for layer in 0..LAYERS {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a layer's count, at most the node count, which this function holds to the nodes ceiling, below 2^31"
        )]
        let count = layer_counts_in.get(layer).copied().unwrap_or(0) as u32;
        layer_counts[layer] = count;
        layer_offsets[layer + 1] = layer_offsets[layer] + count;
    }
    Ok((layer_counts, layer_offsets, nb_point))
}

/// One list as the file holds it, each entry resolved to the node it names
/// and the list ordered by the file's distances with a stable sort, so entries
/// at an equal distance keep the order the file holds them in. Every distance
/// is checked finite on the way. The structure holds targets alone, so the
/// distances are dropped once the list is installed.
fn ordered_list(
    list: &[LoadedEdge],
    layer_offsets: &[u32; LAYERS + 1],
    edges: &mut Vec<(f32, u32)>,
) -> Result<(), String> {
    edges.clear();
    for edge in list {
        edges.push((edge.distance, edge_target(edge, layer_offsets)?));
    }
    edges.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("every distance was checked finite by edge_target")
    });
    Ok(())
}

/// One version 1 list as the node indices it installs as, in the order of its
/// stored distances, stable on ties, written into `targets`. `scratch` holds
/// the list's entries with their distances while it is ordered.
pub(in crate::graph) fn ordered_targets(
    list: &[LoadedEdge],
    layer_offsets: &[u32; LAYERS + 1],
    scratch: &mut Vec<(f32, u32)>,
    targets: &mut Vec<u32>,
) -> Result<(), String> {
    ordered_list(list, layer_offsets, scratch)?;
    targets.clear();
    targets.extend(scratch.iter().map(|&(_, target)| target));
    Ok(())
}

/// The position a node the graph's own insert builds files its record at,
/// being the place its origin id names. Only the graph's tests build that
/// way; an index hands every insertion the position its record holds. An
/// origin id no `u32` can name names no place, so the node is stranded.
fn origin_position(origin_id: usize) -> u32 {
    u32::try_from(origin_id).unwrap_or(Position::NONE)
}

/// Grow `buffer` to hold `capacity` entries without reallocating and to hold
/// no more, which is the request `Vec::with_capacity` makes for an empty one.
fn reserve_exactly<E>(buffer: &mut Vec<E>, capacity: usize) {
    buffer.reserve_exact(capacity.saturating_sub(buffer.len()));
}

/// What [`MutableGraph::arrays`] hands back: the scalars, the layer table,
/// and every buffer with its capacity, its entries widened to `u64`.
#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(super) struct GraphArrays {
    pub(super) scalars: Vec<u64>,
    pub(super) layer_counts: Vec<u32>,
    pub(super) buffers: Vec<(&'static str, usize, Vec<u64>)>,
}
