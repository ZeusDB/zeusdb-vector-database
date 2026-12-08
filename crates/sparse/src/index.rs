//! The structure, and the trait it implements.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tracing::{debug, trace};
use zeusdb_vector_core::{
    magnitude_bits, table_buckets, table_bytes_of, Admit, Bitmap, Budget, CorpusStats, Cost, Dir,
    Error, Hits, Inventory, Ledger, Persist, Position, Prepared, RecordId, Restore, Selectivity,
    Sparse, SparseRef, SparseVector, VectorIndex, SPARSE_BOUND,
};

use crate::calibrate::UnitCosts;
use crate::search::Mode;
use crate::LOG_TARGET;

/// The saturation parameter a term frequency weighted space applies unless
/// told otherwise. The value the weighting is most often published with.
pub const DEFAULT_BM25_K1: f32 = 1.2;

/// The length normalisation parameter a term frequency weighted space
/// applies unless told otherwise. Zero applies none and one applies it in
/// full.
pub const DEFAULT_BM25_B: f32 = 0.75;

/// How a stored value and a query value combine into a score.
///
/// Written into `config.json` by value as `{"type": "dot"}` or
/// `{"type": "bm25", "k1": 1.2, "b": 0.75}`, so a saved space is scored as it
/// was declared. Read back, a term weighting parameter left out takes its
/// published default, so a declaration handed in by name needs only the
/// type; `config.json` names both, so a saved space never takes one.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Weighting {
    /// The product of the stored value and the query value, summed over the
    /// dimensions the two share. The values mean whatever the caller's
    /// encoder decided.
    Dot,
    /// Every stored value is a term frequency, and a query term contributes
    /// its query value times the rarity of the term over the corpus times
    /// the saturated, length-normalised frequency
    ///
    /// ```text
    /// tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / mean_length))
    /// ```
    ///
    /// where `length` is the record's total term frequency, `mean_length`
    /// is the mean over the live records, and rarity is
    /// `ln(1 + (n - df + 0.5) / (df + 0.5))` over a corpus of `n` records
    /// of which `df` carry the term. The corpus is the admitted records by
    /// default; see `IdfScope`. Nothing derived from a corpus statistic is
    /// stored, so every query is scored under the statistics of the moment
    /// and a record leaving or arriving moves no stored weight.
    Bm25 {
        #[serde(default = "default_k1")]
        k1: f32,
        #[serde(default = "default_b")]
        b: f32,
    },
}

fn default_k1() -> f32 {
    DEFAULT_BM25_K1
}

fn default_b() -> f32 {
    DEFAULT_BM25_B
}

impl Weighting {
    /// Term frequency weighting at the published defaults.
    pub const BM25: Weighting = Weighting::Bm25 {
        k1: DEFAULT_BM25_K1,
        b: DEFAULT_BM25_B,
    };

    /// `k1` is finite and at least zero, and `b` is between zero and one.
    /// What a load holds the weighting `config.json` names to; see
    /// [`Weighting::validate_declared`] for a declaration.
    pub fn validate(&self) -> Result<(), Error> {
        if let Weighting::Bm25 { k1, b } = *self {
            if !(k1.is_finite() && k1 >= 0.0) {
                return Err(Error::SparseWeightingInvalid {
                    parameter: "k1",
                    value: k1,
                    rule: "finite and at least zero",
                });
            }
            if !(b.is_finite() && (0.0..=1.0).contains(&b)) {
                return Err(Error::SparseWeightingInvalid {
                    parameter: "b",
                    value: b,
                    rule: "between zero and one",
                });
            }
        }
        Ok(())
    }

    /// The rules of [`Weighting::validate`], and `k1` at most
    /// [`SPARSE_BOUND`]: what a declaration is held to before a space is
    /// built on it. A `k1` past the bound is refused with the whole rule
    /// named, and every other refusal is the one [`Weighting::validate`]
    /// gives.
    pub fn validate_declared(&self) -> Result<(), Error> {
        self.validate()?;
        if let Weighting::Bm25 { k1, .. } = *self {
            if k1 > SPARSE_BOUND {
                return Err(Error::SparseWeightingInvalid {
                    parameter: "k1",
                    value: k1,
                    rule: "finite, at least zero and at most 2^40, 1.099511627776e12",
                });
            }
        }
        Ok(())
    }

    /// Whether every stored value is read as a term frequency, which is
    /// what makes a value at or below zero, or one that is not a whole
    /// number, a refusal at insert.
    pub fn reads_term_frequency(&self) -> bool {
        matches!(self, Weighting::Bm25 { .. })
    }

    /// The rules a record's vector has to satisfy before this rule stores
    /// it: the vector's own three, and on every value where the rule reads
    /// a term frequency, above zero and a whole number, since a term
    /// frequency is a count and the rule's saturation and length read it
    /// as one. The first value breaking a rule is named, the positivity
    /// rule first. What `insert` applies, and what a load applies to a
    /// record of a directory or a journal.
    pub fn validate_record(&self, vector: SparseRef<'_>) -> Result<(), Error> {
        vector.validate()?;
        self.validate_counts(vector)
    }

    /// The rules of [`Weighting::validate_record`], with every value at
    /// most [`SPARSE_BOUND`] in magnitude, as [`SparseRef::validate_bounded`]
    /// holds it. What a collection applies where it admits a new record,
    /// before it writes any other space for the record, so a record refused
    /// here leaves nothing behind.
    pub fn validate_bounded_record(&self, vector: SparseRef<'_>) -> Result<(), Error> {
        vector.validate_bounded()?;
        self.validate_counts(vector)
    }

    /// Every value above zero and a whole number, where the rule reads a
    /// term frequency, the positivity rule first.
    fn validate_counts(&self, vector: SparseRef<'_>) -> Result<(), Error> {
        if self.reads_term_frequency() {
            for (index, &value) in vector.values.iter().enumerate() {
                if value <= 0.0 {
                    return Err(Error::SparseValueNotPositive { index, value });
                }
                if value.fract() != 0.0 {
                    return Err(Error::SparseValueNotWhole { index, value });
                }
            }
        }
        Ok(())
    }

    /// The rule's name, as `config.json` spells its `type` and as a
    /// declaration names it.
    pub fn name(&self) -> &'static str {
        match self {
            Weighting::Dot => "dot",
            Weighting::Bm25 { .. } => "bm25",
        }
    }
}

/// Dead share of a list, in percent of its length, above which a lazy unlink
/// rewrites the list.
pub const DEFAULT_LAZY_THRESHOLD_PERCENT: u32 = 10;

/// What `remove` does to the record's postings.
///
/// Written into `config.json` as `"strand"`, `"lazy"` or `"eager"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unlink {
    /// Leave every posting where it is, counting it dead on its list. The
    /// dead bitmap hides the record and `compact` reclaims the postings. This
    /// is what a graph does with a node.
    Strand,
    /// Count the dead posting on each list the record sits in, and rewrite a
    /// list once its dead share crosses the threshold.
    Lazy,
    /// Remove the posting from every list the record sits in, now. A
    /// `Vec::remove` on a common term's list moves most of the list, which is
    /// where its cost goes.
    Eager,
}

/// How a sparse space is declared.
///
/// Written into `config.json` by value, every field named, so a directory
/// records the declaration itself rather than a name for it. Read back, a
/// field left out takes the value `Default` gives it, so a declaration
/// handed in by name carries only what it sets and the one serde derive
/// serves both the file and the declaration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SparseConfig {
    pub unlink: Unlink,
    /// Dead share, in percent of a list's length, above which a lazy unlink
    /// rewrites the list. Read under `Unlink::Lazy` alone.
    pub lazy_threshold_percent: u32,
    /// The scoring rule.
    pub weighting: Weighting,
}

impl Default for SparseConfig {
    fn default() -> Self {
        SparseConfig {
            unlink: Unlink::Lazy,
            lazy_threshold_percent: DEFAULT_LAZY_THRESHOLD_PERCENT,
            weighting: Weighting::Dot,
        }
    }
}

impl SparseConfig {
    /// The rules a declaration `config.json` holds has to satisfy before a
    /// load builds a space on it.
    pub fn validate(&self) -> Result<(), Error> {
        self.weighting.validate()
    }

    /// The rules a caller's declaration has to satisfy before a space is
    /// built on it, being those of [`SparseConfig::validate`] and `k1` at
    /// most [`SPARSE_BOUND`]. See [`Weighting::validate_declared`].
    pub fn validate_declared(&self) -> Result<(), Error> {
        self.weighting.validate_declared()
    }
}

/// One posting. Eight bytes. The key is the record's position and the weight
/// is the value as given.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct Posting {
    pub(crate) key: u32,
    pub(crate) weight: f32,
}

/// One dimension's postings, sorted by key.
#[derive(Clone, Debug, Default)]
pub(crate) struct PostingList {
    pub(crate) postings: Vec<Posting>,
    /// Postings whose record has been removed and not yet rewritten out.
    /// Maintained under `Unlink::Strand` and `Unlink::Lazy`. `Unlink::Eager`
    /// takes a removed record's postings out, so it stays at zero there.
    pub(crate) dead: u32,
}

/// Where one record's vector sits in the forward arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slot {
    pub(crate) start: u32,
    pub(crate) len: u32,
}

const NEVER_HELD: Slot = Slot {
    start: 0,
    len: u32::MAX,
};

impl Slot {
    #[inline]
    pub(crate) fn held(&self) -> bool {
        self.len != u32::MAX
    }
}

/// The most nonzeros the forward arena holds, removed records' included until
/// a compaction. A span names its start and its length as `u32`s and a length
/// of `u32::MAX` marks a slot never held, so a span that ends within this
/// ceiling has a start, a length and an end a `u32` holds, and a length below
/// the marker.
pub const MAX_FORWARD: usize = u32::MAX as usize - 1;

// The forward arena's ceiling this thread's indexes hold a record to, which a
// test lowers to reach the refusal without gigabytes of postings. Nothing
// outside the tests sees it.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    pub static FORWARD_CEILING: std::cell::Cell<usize> =
        const { std::cell::Cell::new(MAX_FORWARD) };
}

/// The forward arena's ceiling.
#[cfg(any(test, feature = "test-support"))]
fn forward_ceiling() -> usize {
    FORWARD_CEILING.with(std::cell::Cell::get)
}

/// The forward arena's ceiling.
#[cfg(not(any(test, feature = "test-support")))]
fn forward_ceiling() -> usize {
    MAX_FORWARD
}

/// Refuse a record of `nnz` nonzeros where a forward arena holding `held`,
/// and `admitted` more for the records a caller has admitted and not yet
/// inserted, cannot take it. A collection runs this where it admits a
/// record, before anything is recorded for it, and an index runs it as it
/// inserts one. The refusal leaves the space for the caller to name.
pub fn refuse_forward(held: usize, admitted: usize, nnz: usize) -> Result<(), Error> {
    let ceiling = forward_ceiling();
    if held.saturating_add(admitted).saturating_add(nnz) > ceiling {
        return Err(Error::SparseForwardFull {
            space: String::new(),
            held,
            admitted,
            nnz,
            ceiling,
        });
    }
    Ok(())
}

/// Heap bytes the structure holds, by capacity, split by part. The
/// allocator's own overhead sits outside it.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapBytes {
    pub lists_postings: usize,
    pub lists_headers: usize,
    pub map: usize,
    pub forward: usize,
    pub records: usize,
    /// The length per record slot, four bytes each.
    pub lengths: usize,
    /// The dead set and the live set together.
    pub dead: usize,
}

impl HeapBytes {
    pub fn total(&self) -> usize {
        self.lists_postings
            + self.lists_headers
            + self.map
            + self.forward
            + self.records
            + self.lengths
            + self.dead
    }
}

/// The index.
pub struct PostingsIndex {
    pub(crate) config: SparseConfig,
    /// Dimension to slot in `lists`.
    pub(crate) slots_by_dim: HashMap<u32, u32>,
    pub(crate) lists: Vec<PostingList>,
    /// The forward arena. A removed record's span is stranded until `compact`.
    pub(crate) fwd_dims: Vec<u32>,
    pub(crate) fwd_values: Vec<f32>,
    /// By position.
    pub(crate) records: Vec<Slot>,
    /// Each record's length, being the sum of its values, by position and
    /// parallel to `records`. What a term frequency weighting normalises
    /// by, read once per posting the scan admits. Kept under every
    /// weighting, since it costs four bytes a slot and one sum an insert.
    pub(crate) lengths: Vec<f32>,
    /// One past the largest internal id inserted since the index was made,
    /// restored or cleared, which the artefact records as its slot count and
    /// a load holds to the last internal id the collection issued.
    pub(crate) slot_count: usize,
    /// Records removed and not yet compacted out.
    pub(crate) dead: Bitmap,
    /// Records held and not removed, being what `holds` answers, as a set a
    /// filter's bitmap can be intersected with in a walk over words.
    pub(crate) live_set: Bitmap,
    pub(crate) dead_records: usize,
    pub(crate) live: usize,
    pub(crate) live_nnz: usize,
    /// The sum of every live record's length, so the mean is a division.
    /// Recomputed from the records at compaction, which bounds the drift a
    /// running sum of single-precision lengths accumulates.
    pub(crate) live_length: f64,
    /// Postings in every list, live and dead.
    pub(crate) postings_total: usize,
    pub(crate) dead_postings: usize,
    /// What a posting visit, a rejected posting and a merged element cost on
    /// this machine, timed on this index or taken from the floor.
    pub(crate) units: UnitCosts,
}

/// What a close-up replaces in a postings index, built off to the side by
/// [`PostingsIndex::closed_up`] and swapped in by
/// [`PostingsIndex::swap_parts`]: the lists, the record table, the lengths,
/// the live and dead sets and the counts the dropped dead postings move. The
/// swap trades the parts with the index's own, so once it has run the value
/// holds the index's old parts, for the caller to drop with no guard held.
/// The forward arena, the dimension map, the live counts and the slot count
/// do not change at a close-up and are not among them.
pub struct PostingsParts {
    lists: Vec<PostingList>,
    records: Vec<Slot>,
    lengths: Vec<f32>,
    live_set: Bitmap,
    dead: Bitmap,
    dead_records: usize,
    postings_total: usize,
    dead_postings: usize,
}

impl PostingsIndex {
    /// An empty index. Its unit costs are the compiled-in floor until it is
    /// large enough to time; see [`PostingsIndex::calibrate`].
    pub fn new(config: SparseConfig) -> Self {
        PostingsIndex {
            config,
            slots_by_dim: HashMap::new(),
            lists: Vec::new(),
            fwd_dims: Vec::new(),
            fwd_values: Vec::new(),
            records: Vec::new(),
            lengths: Vec::new(),
            slot_count: 0,
            dead: Bitmap::default(),
            live_set: Bitmap::default(),
            dead_records: 0,
            live: 0,
            live_nnz: 0,
            live_length: 0.0,
            postings_total: 0,
            dead_postings: 0,
            units: UnitCosts::FLOOR,
        }
    }

    /// An empty index with the forward arena reserved for `records` records
    /// of `nnz_per_record` nonzeros, so the arena is not doubled into being.
    pub fn with_capacity(config: SparseConfig, records: usize, nnz_per_record: usize) -> Self {
        let mut index = Self::new(config);
        let nnz = records.saturating_mul(nnz_per_record);
        index.fwd_dims.reserve(nnz);
        index.fwd_values.reserve(nnz);
        index.records.reserve(records.saturating_add(1));
        index.lengths.reserve(records.saturating_add(1));
        index
    }

    pub fn config(&self) -> &SparseConfig {
        &self.config
    }

    /// Mean length of the live records, being the mean sum of values. Zero
    /// for an empty index.
    pub fn mean_length(&self) -> f64 {
        if self.live == 0 {
            0.0
        } else {
            self.live_length / self.live as f64
        }
    }

    /// The length of one live record, being the sum of its values.
    pub fn length_of(&self, at: Position) -> Option<f32> {
        self.slot_of(at).map(|_| self.lengths[at.slot()])
    }

    /// The live set, being every record `holds` answers true for.
    pub fn live_set(&self) -> &Bitmap {
        &self.live_set
    }

    /// Document frequency of a dimension, being the live postings on its
    /// list. Inherent rather than on the trait, because a corpus statistic is
    /// this crate's own.
    pub fn df(&self, dim: u32) -> usize {
        self.slots_by_dim.get(&dim).map_or(0, |&s| {
            let list = &self.lists[s as usize];
            list.postings.len() - list.dead as usize
        })
    }

    pub fn distinct_dims(&self) -> usize {
        self.lists.len()
    }

    /// The largest dimension any list is kept for, or `None` on an index
    /// that has seen no posting. What a text layer's dictionary is checked
    /// against, since every dimension of a text space is a term id the
    /// dictionary issued.
    pub fn max_dim(&self) -> Option<u32> {
        self.slots_by_dim.keys().copied().max()
    }

    pub fn postings_total(&self) -> usize {
        self.postings_total
    }

    pub fn dead_postings(&self) -> usize {
        self.dead_postings
    }

    pub fn dead_records(&self) -> usize {
        self.dead_records
    }

    /// Whether the forward arena holds a nonzero no live record owns, which
    /// only [`PostingsIndex::compact`] rewrites it without. A removal leaves
    /// its record's span there, a close-up drops the dead records' postings
    /// and keeps their spans, and [`PostingsIndex::join_dimension`] leaves
    /// the place a record that held both dimensions gave up.
    pub fn holds_removed_spans(&self) -> bool {
        self.fwd_dims.len() > self.live_nnz
    }

    /// Mean live nonzeros per live record.
    pub fn mean_nnz(&self) -> f64 {
        if self.live == 0 {
            0.0
        } else {
            self.live_nnz as f64 / self.live as f64
        }
    }

    /// The unit costs the index prices a search with.
    pub fn unit_costs(&self) -> UnitCosts {
        self.units
    }

    /// Slots the record table holds, being one past the largest position
    /// inserted since the last close-up. The scratch accumulator is sized to
    /// it.
    pub(crate) fn slots(&self) -> usize {
        self.records.len()
    }

    /// One past the largest position the record table reaches, which is never
    /// past the collection's own extent.
    pub fn extent(&self) -> usize {
        self.records.len()
    }

    /// The slot count the artefact records; see the field.
    pub(crate) fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// Whether every posting is keyed by a position the record table holds a
    /// record at, live or dead, each list in strictly increasing key order,
    /// each list's dead count is the postings on it whose position is in the
    /// dead set, the dead postings are the sum of those counts, the dead set
    /// lies inside the records held and its size is the dead record count,
    /// the live count and the live set's size are the records held and not
    /// dead, the length table is the record table's length, and the slot
    /// count reaches past every record. Every write keeps it true.
    pub fn keys_agree(&self) -> bool {
        let held = |key: usize| self.records.get(key).is_some_and(Slot::held);
        let mut counted_dead = 0usize;
        let lists = self.lists.iter().all(|list| {
            let dead_keys = list
                .postings
                .iter()
                .filter(|p| self.dead.contains(p.key as usize))
                .count();
            counted_dead += list.dead as usize;
            list.postings.iter().all(|p| held(p.key as usize))
                && list
                    .postings
                    .windows(2)
                    .all(|pair| pair[0].key < pair[1].key)
                && dead_keys == list.dead as usize
        });
        let mut dead = 0usize;
        let mut dead_within = true;
        self.dead.for_each(|at| {
            dead += 1;
            dead_within &= held(at);
        });
        let live = (0..self.records.len())
            .filter(|&at| held(at) && !self.dead.contains(at))
            .count();
        lists
            && counted_dead == self.dead_postings
            && dead_within
            && dead == self.dead_records
            && live == self.live
            && self.live_set.count() == self.live
            && self.lengths.len() == self.records.len()
            && self.slot_count >= self.records.len()
    }

    /// Heap bytes the structure holds, by capacity, split by part.
    pub fn heap_bytes(&self) -> HeapBytes {
        let lists_postings: usize = self
            .lists
            .iter()
            .map(|l| l.postings.capacity() * std::mem::size_of::<Posting>())
            .sum();
        let lists_headers = self.lists.capacity() * std::mem::size_of::<PostingList>();
        // The map from a dimension to its list takes inserts alone and is
        // sized again only by `compact`, so its capacity gives the buckets
        // its table holds, which are priced with their control bytes and the
        // control tail. See `zeusdb_vector_core::table`.
        let map = table_bytes_of::<u32, u32>(table_buckets(self.slots_by_dim.capacity()));
        let forward = self.fwd_dims.capacity() * 4 + self.fwd_values.capacity() * 4;
        let records = self.records.capacity() * std::mem::size_of::<Slot>();
        let lengths = self.lengths.capacity() * 4;
        let dead = self.dead.heap_bytes() + self.live_set.heap_bytes();
        HeapBytes {
            lists_postings,
            lists_headers,
            map,
            forward,
            records,
            lengths,
            dead,
        }
    }

    /// Postings a scan for `query` would visit, dead ones included.
    pub fn scan_postings(&self, query: SparseRef<'_>) -> usize {
        query
            .dims
            .iter()
            .filter_map(|d| self.slots_by_dim.get(d))
            .map(|&s| self.lists[s as usize].postings.len())
            .sum()
    }

    pub(crate) fn slot_of(&self, at: Position) -> Option<Slot> {
        let slot = *self.records.get(at.slot())?;
        if slot.held() && !self.dead.contains(at.slot()) {
            Some(slot)
        } else {
            None
        }
    }

    pub(crate) fn forward(&self, slot: Slot) -> SparseRef<'_> {
        let (s, e) = (slot.start as usize, (slot.start + slot.len) as usize);
        SparseRef {
            dims: &self.fwd_dims[s..e],
            values: &self.fwd_values[s..e],
        }
    }

    /// Nonzeros the forward arena holds, removed records' spans included
    /// until a compaction, which is what [`MAX_FORWARD`] bounds.
    pub fn forward_len(&self) -> usize {
        self.fwd_dims.len()
    }

    /// The first value a live record holds whose magnitude passes
    /// [`SPARSE_BOUND`], with the record's position and the value's index
    /// in the record's vector, the records taken in position order. `None`
    /// for every index this build writes, since a collection admits no such
    /// value.
    ///
    /// One pass over the forward arena with no early exit settles an index
    /// that holds no such value, removed records' spans included, and only
    /// an arena that holds one is walked record by record. A load asks this
    /// once the space is read and any journal replayed.
    pub fn first_value_past_bound(&self) -> Option<(Position, usize, f32)> {
        let within = SPARSE_BOUND.to_bits();
        let past = self.fwd_values.iter().fold(false, |past, &value| {
            past | (magnitude_bits(value) > within)
        });
        if !past {
            return None;
        }
        (0..self.records.len()).find_map(|slot| {
            let at = Position::from_slot(slot);
            let vector = self.forward(self.slot_of(at)?);
            let (index, &value) = vector
                .values
                .iter()
                .enumerate()
                .find(|(_, value)| magnitude_bits(**value) > within)?;
            Some((at, index, value))
        })
    }

    /// Rewrite one list without its dead postings.
    fn compact_list(&mut self, slot: usize) {
        let dead = &self.dead;
        let list = &mut self.lists[slot];
        let before = list.postings.len();
        list.postings.retain(|p| !dead.contains(p.key as usize));
        let removed = before - list.postings.len();
        list.dead = 0;
        self.postings_total -= removed;
        self.dead_postings -= removed;
        trace!(
            target: LOG_TARGET,
            operation = "list_rewrite",
            list = slot,
            removed = removed,
            remaining = list.postings.len(),
            "Rewrote a posting list without its dead postings"
        );
    }

    /// Rewrite every list and the forward arena without the dead records,
    /// keeping every live record's position, and return every buffer's spare
    /// capacity to the allocator.
    ///
    /// What the collection's `compact` calls for a sparse space. A built
    /// index holds `Vec` slack, which the shrink reclaims. The unit costs are
    /// timed again afterwards, since the lists the scan reads have just
    /// changed shape.
    pub fn compact(&mut self) {
        let postings_before = self.postings_total;
        let dead_before = self.dead_records;
        for slot in 0..self.lists.len() {
            if self.lists[slot].dead > 0 {
                self.compact_list(slot);
            }
            self.lists[slot].postings.shrink_to_fit();
        }
        // The forward arena, rebuilt in position order, and the length total
        // summed again from the records that survive.
        let mut dims = Vec::with_capacity(self.live_nnz);
        let mut values = Vec::with_capacity(self.live_nnz);
        let mut live_length = 0f64;
        for (at, slot) in self.records.iter_mut().enumerate() {
            if !slot.held() {
                continue;
            }
            if self.dead.contains(at) {
                *slot = NEVER_HELD;
                self.lengths[at] = 0.0;
                continue;
            }
            let (s, e) = (slot.start as usize, (slot.start + slot.len) as usize);
            let start = u32::try_from(dims.len()).expect(
                "the rebuilt arena holds the live records' nonzeros, which the forward arena's \
                 ceiling held within a u32",
            );
            dims.extend_from_slice(&self.fwd_dims[s..e]);
            values.extend_from_slice(&self.fwd_values[s..e]);
            slot.start = start;
            live_length += self.lengths[at] as f64;
        }
        self.fwd_dims = dims;
        self.fwd_values = values;
        self.live_length = live_length;
        self.dead = Bitmap::default();
        self.dead_records = 0;
        self.lists.shrink_to_fit();
        self.records.shrink_to_fit();
        self.lengths.shrink_to_fit();
        self.slots_by_dim.shrink_to_fit();
        debug_assert_eq!(self.dead_postings, 0);
        debug!(
            target: LOG_TARGET,
            operation = "compact",
            postings_before = postings_before,
            postings_after = self.postings_total,
            dead_records = dead_before,
            live_records = self.live,
            "Compacted the sparse index"
        );
        self.calibrate();
    }

    /// Join the postings of the dimension `from` to those of `into`, record
    /// by record, so each record that held `from` holds `into` with the
    /// value it held at `from`, added to the value it held at `into` where it
    /// held both. `from` keeps its list, with no posting on it.
    ///
    /// What a load does to a text space whose dictionary holds two terms the
    /// built-in tokenizer hands over as one, so the space holds what that
    /// tokenizer builds from the same texts. The joined list keeps its key
    /// order and counts its dead postings, and a record's length, being the
    /// sum of its values, does not change. Each live record's span is
    /// rewritten in place in dimension order, and one that held both
    /// dimensions gives up the last place of its span, which no record then
    /// owns until [`PostingsIndex::compact`] rewrites the arena. A removed
    /// record's span is read by nothing again and is left as it is. Nothing
    /// changes where `from` is `into` or holds no posting.
    pub fn join_dimension(&mut self, from: u32, into: u32) {
        if from == into {
            return;
        }
        let Some(&from_slot) = self.slots_by_dim.get(&from) else {
            return;
        };
        let moved = std::mem::take(&mut self.lists[from_slot as usize]);
        if moved.postings.is_empty() {
            return;
        }
        let into_slot = match self.slots_by_dim.get(&into) {
            Some(&slot) => slot as usize,
            None => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a new list's slot, below 2^32, since each list holds a distinct u32 dimension"
                )]
                let slot = self.lists.len() as u32;
                self.lists.push(PostingList::default());
                self.slots_by_dim.insert(into, slot);
                slot as usize
            }
        };
        let held = std::mem::take(&mut self.lists[into_slot]);
        let mut postings = Vec::with_capacity(held.postings.len() + moved.postings.len());
        let (mut a, mut b) = (0usize, 0usize);
        let (mut both, mut both_dead) = (0usize, 0u32);
        while a < held.postings.len() && b < moved.postings.len() {
            let (h, m) = (held.postings[a], moved.postings[b]);
            match h.key.cmp(&m.key) {
                std::cmp::Ordering::Less => {
                    postings.push(h);
                    a += 1;
                }
                std::cmp::Ordering::Greater => {
                    postings.push(m);
                    b += 1;
                }
                std::cmp::Ordering::Equal => {
                    postings.push(Posting {
                        key: h.key,
                        weight: h.weight + m.weight,
                    });
                    both += 1;
                    both_dead += u32::from(self.dead.contains(h.key as usize));
                    a += 1;
                    b += 1;
                }
            }
        }
        postings.extend_from_slice(&held.postings[a..]);
        postings.extend_from_slice(&moved.postings[b..]);
        self.lists[into_slot] = PostingList {
            postings,
            dead: held.dead + moved.dead - both_dead,
        };
        self.postings_total -= both;
        self.dead_postings -= both_dead as usize;
        for posting in &moved.postings {
            let at = posting.key as usize;
            if !self.dead.contains(at) {
                self.join_in_span(at, from, into);
            }
        }
    }

    /// Rewrite the span of the live record at `at`, which holds `from`, to
    /// hold `into` in its place in dimension order, adding the two values
    /// where the span holds both, which shortens it by one.
    fn join_in_span(&mut self, at: usize, from: u32, into: u32) {
        let slot = self.records[at];
        let (s, e) = (slot.start as usize, (slot.start + slot.len) as usize);
        let dims = &mut self.fwd_dims[s..e];
        let values = &mut self.fwd_values[s..e];
        let i = dims
            .binary_search(&from)
            .expect("a live record on a dimension's list holds that dimension in its span");
        match dims.binary_search(&into) {
            Ok(k) => {
                values[k] += values[i];
                dims.copy_within(i + 1.., i);
                values.copy_within(i + 1.., i);
                self.records[at].len -= 1;
                self.live_nnz -= 1;
            }
            Err(k) if k > i => {
                let value = values[i];
                dims.copy_within(i + 1..k, i);
                values.copy_within(i + 1..k, i);
                dims[k - 1] = into;
                values[k - 1] = value;
            }
            Err(k) => {
                let value = values[i];
                dims.copy_within(k..i, k + 1);
                values.copy_within(k..i, k + 1);
                dims[k] = into;
                values[k] = value;
            }
        }
    }

    /// Move every record the collection holds to the front, keeping their
    /// order, so the record at `old_of_new[k]` is at `k`.
    ///
    /// `old_of_new` lists the positions the collection holds in increasing
    /// order, and `new_of_old` is its inverse, each hole there holding
    /// [`Position::NONE`]. A record this space holds dead sits at a hole,
    /// which has no new position, so its postings go first: every list
    /// holding a dead posting is rewritten without it and the dead set is
    /// emptied. The forward arena keeps the dead spans until the next
    /// compaction rewrites it, as it keeps them between compactions. Every
    /// posting's key is then rewritten through `new_of_old`, which keeps every
    /// list sorted since the map keeps order, and the record table, the
    /// lengths and the live set move with the records and give back what
    /// they hold past them, as a compaction gives back its slack. The slot
    /// count is one past the largest internal id inserted, which nothing here
    /// moves.
    ///
    /// The close-up a collection runs is [`PostingsIndex::closed_up`] and
    /// [`PostingsIndex::swap_parts`]. This is the same pass made in place,
    /// kept for the tests that hold the two to the same result.
    #[cfg(any(test, feature = "test-support"))]
    pub fn close_up(&mut self, old_of_new: &[u32], new_of_old: &[u32]) {
        if self.dead_records > 0 {
            for slot in 0..self.lists.len() {
                if self.lists[slot].dead > 0 {
                    self.compact_list(slot);
                }
            }
            self.dead_records = 0;
        }
        self.dead = Bitmap::default();
        debug_assert_eq!(self.dead_postings, 0);
        for list in self.lists.iter_mut() {
            for posting in list.postings.iter_mut() {
                posting.key = new_of_old[posting.key as usize];
            }
        }
        let mut extent = 0usize;
        for (k, &old) in old_of_new.iter().enumerate() {
            let old = old as usize;
            if k >= self.records.len() {
                break;
            }
            let (slot, length) = match self.records.get(old) {
                Some(&slot) => (slot, self.lengths[old]),
                None => (NEVER_HELD, 0.0),
            };
            self.records[k] = slot;
            self.lengths[k] = length;
            if slot.held() {
                extent = k + 1;
            }
        }
        self.records.truncate(extent);
        self.records.shrink_to_fit();
        self.lengths.truncate(extent);
        self.lengths.shrink_to_fit();
        self.live_set = Bitmap::with_slots(extent);
        for (at, slot) in self.records.iter().enumerate() {
            if slot.held() {
                self.live_set.insert(at);
            }
        }
    }

    /// The parts `PostingsIndex::close_up` leaves, built from this index
    /// and leaving it as it is, so a search goes on reading the index while
    /// they are made.
    ///
    /// Every list is copied with each posting's key rewritten through
    /// `new_of_old`, which keeps it sorted, and where the index holds a dead
    /// record, a list counting a dead posting is copied without the dead
    /// postings, which the posting counts lose. The record table and the
    /// lengths are copied with the record at `old_of_new[k]` at `k`, up to
    /// the last record held, and the live set is rebuilt over them. The dead
    /// set is empty. Each part takes the capacity the pass in place leaves
    /// it: the list headers and each list what they hold, and the record
    /// table, the lengths and the live set the records they reach.
    pub fn closed_up(&self, old_of_new: &[u32], new_of_old: &[u32]) -> PostingsParts {
        let purge = self.dead_records > 0;
        let mut removed = 0usize;
        let mut lists = Vec::with_capacity(self.lists.capacity());
        for list in &self.lists {
            let drop_dead = purge && list.dead > 0;
            let mut postings = Vec::with_capacity(list.postings.capacity());
            for posting in &list.postings {
                if drop_dead && self.dead.contains(posting.key as usize) {
                    removed += 1;
                    continue;
                }
                postings.push(Posting {
                    key: new_of_old[posting.key as usize],
                    weight: posting.weight,
                });
            }
            lists.push(PostingList {
                postings,
                dead: if drop_dead { 0 } else { list.dead },
            });
        }
        let reach = old_of_new.len().min(self.records.len());
        let extent = old_of_new[..reach]
            .iter()
            .rposition(|&old| self.records.get(old as usize).is_some_and(Slot::held))
            .map_or(0, |last| last + 1);
        let mut records = Vec::with_capacity(extent);
        let mut lengths = Vec::with_capacity(extent);
        for &old in &old_of_new[..extent] {
            match self.records.get(old as usize) {
                Some(&slot) => {
                    records.push(slot);
                    lengths.push(self.lengths[old as usize]);
                }
                None => {
                    records.push(NEVER_HELD);
                    lengths.push(0.0);
                }
            }
        }
        let mut live_set = Bitmap::with_slots(extent);
        for (at, slot) in records.iter().enumerate() {
            if slot.held() {
                live_set.insert(at);
            }
        }
        debug_assert_eq!(
            self.dead_postings, removed,
            "a close-up drops every dead posting"
        );
        PostingsParts {
            lists,
            records,
            lengths,
            live_set,
            dead: Bitmap::default(),
            dead_records: 0,
            postings_total: self.postings_total - removed,
            dead_postings: self.dead_postings - removed,
        }
    }

    /// Trade this index's parts for `parts`, which
    /// [`PostingsIndex::closed_up`] built from it, so the index holds the
    /// closed-up parts and `parts` the index's old ones. Moves alone, so a
    /// caller holding the index's write guard holds it for the swap and
    /// nothing else.
    pub fn swap_parts(&mut self, parts: &mut PostingsParts) {
        std::mem::swap(&mut self.lists, &mut parts.lists);
        std::mem::swap(&mut self.records, &mut parts.records);
        std::mem::swap(&mut self.lengths, &mut parts.lengths);
        std::mem::swap(&mut self.live_set, &mut parts.live_set);
        std::mem::swap(&mut self.dead, &mut parts.dead);
        std::mem::swap(&mut self.dead_records, &mut parts.dead_records);
        std::mem::swap(&mut self.postings_total, &mut parts.postings_total);
        std::mem::swap(&mut self.dead_postings, &mut parts.dead_postings);
    }

    /// Every part of the index, each with its capacity, for a test that
    /// holds two indexes to be the same postings and tables. Absent from
    /// every build that is not a test.
    #[cfg(any(test, feature = "test-support"))]
    pub fn layout(&self) -> Vec<(&'static str, usize, String)> {
        let lists: Vec<String> = self
            .lists
            .iter()
            .map(|list| {
                let postings: Vec<(u32, u32)> = list
                    .postings
                    .iter()
                    .map(|posting| (posting.key, posting.weight.to_bits()))
                    .collect();
                format!(
                    "capacity {} dead {} {postings:?}",
                    list.postings.capacity(),
                    list.dead
                )
            })
            .collect();
        let records: Vec<(u32, u32)> = self
            .records
            .iter()
            .map(|slot| (slot.start, slot.len))
            .collect();
        let lengths: Vec<u32> = self.lengths.iter().map(|length| length.to_bits()).collect();
        let (dead, dead_capacity) = self.dead.words_held();
        let (live, live_capacity) = self.live_set.words_held();
        vec![
            ("lists", self.lists.capacity(), format!("{lists:?}")),
            ("records", self.records.capacity(), format!("{records:?}")),
            ("lengths", self.lengths.capacity(), format!("{lengths:?}")),
            ("dead", dead_capacity, format!("{dead:?}")),
            ("live_set", live_capacity, format!("{live:?}")),
            (
                "fwd_dims",
                self.fwd_dims.capacity(),
                format!("{:?}", self.fwd_dims),
            ),
            (
                "counts",
                0,
                format!(
                    "{:?}",
                    (
                        self.slot_count,
                        self.dead_records,
                        self.live,
                        self.live_nnz,
                        self.live_length.to_bits(),
                        self.postings_total,
                        self.dead_postings
                    )
                ),
            ),
        ]
    }

    /// What the index holds, whatever the capacities, the order of the lists
    /// and the places in the arena, for a test that holds two indexes to the
    /// same postings and records. Each dimension's list as its dead count
    /// and its postings, in increasing dimension, each live record's vector
    /// by position, the lengths and the counts. Absent from every build that
    /// is not a test.
    #[cfg(any(test, feature = "test-support"))]
    pub fn contents(&self) -> Vec<(&'static str, String)> {
        // A dimension, its list's dead count and its postings.
        type List = (u32, u32, Vec<(u32, u32)>);
        let mut lists: Vec<List> = self
            .slots_by_dim
            .iter()
            .map(|(&dim, &slot)| {
                let list = &self.lists[slot as usize];
                let postings = list
                    .postings
                    .iter()
                    .map(|posting| (posting.key, posting.weight.to_bits()))
                    .collect();
                (dim, list.dead, postings)
            })
            .collect();
        lists.sort_unstable_by_key(|&(dim, _, _)| dim);
        let records: Vec<(usize, Vec<u32>, Vec<u32>)> = (0..self.records.len())
            .filter_map(|at| {
                let vector = self.forward(self.slot_of(Position::from_slot(at))?);
                let values = vector.values.iter().map(|value| value.to_bits()).collect();
                Some((at, vector.dims.to_vec(), values))
            })
            .collect();
        let lengths: Vec<u32> = self.lengths.iter().map(|length| length.to_bits()).collect();
        vec![
            ("lists", format!("{lists:?}")),
            ("records", format!("{records:?}")),
            ("lengths", format!("{lengths:?}")),
            (
                "counts",
                format!(
                    "{:?}",
                    (
                        self.slot_count,
                        self.dead_records,
                        self.live,
                        self.live_nnz,
                        self.live_length.to_bits(),
                        self.postings_total,
                        self.dead_postings
                    )
                ),
            ),
        ]
    }

    /// Raise the slot count past the internal id `id`, which a caller does
    /// once the record it inserted under that id is in.
    pub(crate) fn count_slot(&mut self, id: RecordId) {
        self.slot_count = self.slot_count.max(id.slot() + 1);
    }

    /// Insert one record at its position `at`, with the checks every caller
    /// wants, being the record's own rules, the forward arena's ceiling and
    /// a position the index holds live or removed, all before anything is
    /// written. The caller raises the slot count by the record's internal id
    /// once the record is in, through [`PostingsIndex::count_slot`].
    pub(crate) fn insert_record(
        &mut self,
        at: Position,
        vector: SparseRef<'_>,
    ) -> Result<(), Error> {
        self.config.weighting.validate_record(vector)?;
        let nnz = vector.dims.len();
        refuse_forward(self.fwd_dims.len(), 0, nnz)?;
        let slot_index = at.slot();
        if slot_index >= self.records.len() {
            self.records.resize(slot_index + 1, NEVER_HELD);
            self.lengths.resize(slot_index + 1, 0.0);
        }
        if self.records[slot_index].held() && !self.dead.contains(slot_index) {
            return Err(Error::RecordAlreadyHeld { id: at.0 });
        }
        if self.dead.contains(slot_index) {
            // A removed position keeps its postings on their lists under the
            // strand and lazy policies, keyed by the position, until a
            // compaction or a close-up drops them, so a record taken at it
            // would read them as its own. The collection files every record
            // at a new position and never takes one.
            return Err(Error::RecordRemoved { id: at.0 });
        }
        let start = u32::try_from(self.fwd_dims.len())
            .expect("the forward arena is held within its ceiling, which no u32 offset passes");
        let len = u32::try_from(nnz)
            .expect("a record's nonzeros are held within the forward arena's ceiling");
        self.fwd_dims.extend_from_slice(vector.dims);
        self.fwd_values.extend_from_slice(vector.values);
        self.records[slot_index] = Slot { start, len };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a record's length summed in f64 and kept as the f32 the scorer reads, not an offset, a count, an index or an id"
        )]
        let length = vector.values.iter().map(|&v| v as f64).sum::<f64>() as f32;
        self.lengths[slot_index] = length;
        self.live_length += length as f64;
        self.live_set.insert(slot_index);

        for (&d, &w) in vector.dims.iter().zip(vector.values) {
            let slot = match self.slots_by_dim.get(&d) {
                Some(&s) => s,
                None => {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a new list's slot, below 2^32, since each list holds a distinct u32 dimension"
                    )]
                    let s = self.lists.len() as u32;
                    self.lists.push(PostingList::default());
                    self.slots_by_dim.insert(d, s);
                    s
                }
            };
            let list = &mut self.lists[slot as usize].postings;
            match list.last() {
                Some(last) if last.key >= at.0 => {
                    // The engine never takes this path. It exists so the
                    // sorted-by-key property is the structure's and not the
                    // caller's.
                    match list.binary_search_by_key(&at.0, |p| p.key) {
                        Ok(found) => {
                            list[found] = Posting {
                                key: at.0,
                                weight: w,
                            }
                        }
                        Err(found) => list.insert(
                            found,
                            Posting {
                                key: at.0,
                                weight: w,
                            },
                        ),
                    }
                }
                _ => list.push(Posting {
                    key: at.0,
                    weight: w,
                }),
            }
        }
        self.live += 1;
        self.live_nnz += nnz;
        self.postings_total += nnz;
        Ok(())
    }

    /// The whole of a removal, under the configured policy.
    fn remove_record(&mut self, at: Position) -> Result<(), Error> {
        let Some(slot) = self.slot_of(at) else {
            return Err(Error::RecordNotHeld { id: at.0 });
        };
        self.dead.insert(at.slot());
        self.live_set.remove(at.slot());
        self.dead_records += 1;
        self.live -= 1;
        self.live_nnz -= slot.len as usize;
        self.live_length -= self.lengths[at.slot()] as f64;
        let (s, e) = (slot.start as usize, (slot.start + slot.len) as usize);
        match self.config.unlink {
            Unlink::Strand => {
                // The posting stays and is counted on its list, so `df`
                // reports live postings under every policy. What stranding
                // saves against the lazy policy is the rewrite alone.
                self.dead_postings += slot.len as usize;
                for i in s..e {
                    let d = self.fwd_dims[i];
                    let list_slot = self.slots_by_dim[&d];
                    self.lists[list_slot as usize].dead += 1;
                }
            }
            Unlink::Lazy => {
                self.dead_postings += slot.len as usize;
                let threshold = self.config.lazy_threshold_percent as usize;
                let mut to_compact: Vec<usize> = Vec::new();
                for i in s..e {
                    let d = self.fwd_dims[i];
                    let list_slot = self.slots_by_dim[&d] as usize;
                    let list = &mut self.lists[list_slot];
                    list.dead += 1;
                    if list.dead as usize * 100 > list.postings.len() * threshold {
                        to_compact.push(list_slot);
                    }
                }
                for list_slot in to_compact {
                    self.compact_list(list_slot);
                }
            }
            Unlink::Eager => {
                for i in s..e {
                    let d = self.fwd_dims[i];
                    let list_slot = self.slots_by_dim[&d];
                    let list = &mut self.lists[list_slot as usize].postings;
                    if let Ok(pos) = list.binary_search_by_key(&at.0, |p| p.key) {
                        list.remove(pos);
                        self.postings_total -= 1;
                    }
                }
            }
        }
        Ok(())
    }
}

impl VectorIndex<Sparse> for PostingsIndex {
    fn len(&self) -> usize {
        self.live
    }

    fn holds(&self, at: Position) -> bool {
        self.slot_of(at).is_some()
    }

    /// Nothing to plan. A postings insert reads nothing from the index before
    /// it writes, so the whole of it runs under the write guard.
    ///
    /// Each time the live count doubles past the smallest index worth
    /// timing, the unit costs are timed again, so an index built by
    /// insertion prices its searches on what it holds rather than on the
    /// floor it started from. A restore replays through `insert_record`
    /// instead and times itself once at the end.
    fn insert(
        &mut self,
        at: Position,
        id: RecordId,
        vector: SparseRef<'_>,
        _prepared: Prepared,
    ) -> Result<(), Error> {
        self.insert_record(at, vector)?;
        self.count_slot(id);
        if self.live.is_power_of_two() && self.live >= crate::calibrate::CALIBRATION_MIN_RECORDS {
            self.calibrate();
        }
        Ok(())
    }

    fn remove(&mut self, at: Position) -> Result<(), Error> {
        self.remove_record(at)
    }

    /// Dead postings, which is what a compaction reclaims here.
    fn stranded(&self) -> usize {
        self.dead_postings
    }

    fn vector(&self, at: Position) -> Option<SparseRef<'_>> {
        self.slot_of(at).map(|slot| self.forward(slot))
    }

    fn recover(&self, at: Position) -> Option<SparseVector> {
        self.vector(at).map(|v| SparseVector {
            dims: v.dims.to_vec(),
            values: v.values.to_vec(),
        })
    }

    fn search(
        &self,
        query: SparseRef<'_>,
        k: usize,
        admit: &dyn Admit,
        budget: &Budget,
    ) -> Result<Hits, Error> {
        // `ef`, `fetch` and `rerank` name nothing a postings scan has. The
        // two knobs read are the boundary tie rule and the corpus the term
        // weighting counts over.
        self.search_scoped(
            Mode::Auto,
            query,
            k,
            admit,
            budget.boundary_ties,
            budget.idf,
        )
    }

    fn cost(&self, query: SparseRef<'_>, k: usize, admitted: Option<&Selectivity>) -> Cost {
        let _ = k;
        let scan = self.scan_postings(query);
        let work_ns = match admitted {
            Some(sel) => {
                // The admit set a planner describes is one the collection
                // builds, and every one of those is a bitmap or a sorted
                // list, so the two arms the search would choose between are
                // the bitmap scan and the enumerate-driven path.
                let (scan_ns, enumerate_ns) =
                    self.arm_costs(scan, sel.expected as usize, true, query.nnz());
                if self.config.weighting.reads_term_frequency() {
                    // A term weighting under an admit set first counts the
                    // query's postings under it, which is the scan's
                    // predicate loop without its accumulate on the bitmap
                    // arm and a second merge pass on the enumerate arm.
                    let (walk_ns, _) = self.arm_costs(scan, 0, true, query.nnz());
                    let frac = (sel.expected as f64 / self.live.max(1) as f64).min(1.0);
                    let walk_ns = walk_ns
                        + scan as f64 * 2.0 * frac * (1.0 - frac) * self.units.mispredict_ns;
                    (scan_ns + walk_ns).min(2.0 * enumerate_ns)
                } else {
                    scan_ns.min(enumerate_ns)
                }
            }
            None => scan as f64 * self.units.posting_ns,
        };
        Cost {
            work_ns,
            exact: true,
        }
    }

    fn corpus_stats(&self, dims: &[u32], admit: &dyn Admit) -> Option<CorpusStats> {
        Some(self.stats_under(dims, admit))
    }
}

// ---------------------------------------------------------------------------
// Persistence. One artefact, live records only, ids kept.
// ---------------------------------------------------------------------------

impl PostingsIndex {
    /// Write the artefact under `prefix`, naming the record at each position
    /// by the internal id `id_of` gives it, which is what a collection's save
    /// does: the artefact names records by internal id, and a position is
    /// never written.
    pub fn write_with(
        &self,
        prefix: &str,
        dir: &dyn Dir,
        ledger: &mut dyn Ledger,
        id_of: &dyn Fn(usize) -> u32,
    ) -> Result<(), Error> {
        crate::persist::write(self, prefix, dir, ledger, id_of)
    }
}

impl Persist for PostingsIndex {
    /// Write the artefact under `prefix`, naming each record by its position,
    /// which is an index whose positions are its internal ids, as an index
    /// filled on its own is. A collection writes through
    /// [`PostingsIndex::write_with`].
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a position as an internal id, for an index filled on its own, below its record table's length"
    )]
    fn write(&self, prefix: &str, dir: &dyn Dir, ledger: &mut dyn Ledger) -> Result<(), Error> {
        crate::persist::write(self, prefix, dir, ledger, &|at| at as u32)
    }

    fn artefact_names(&self, prefix: &str) -> Vec<String> {
        vec![crate::persist::artefact_name(prefix)]
    }
}

impl Restore for PostingsIndex {
    type Config = SparseConfig;

    fn restore(
        config: &SparseConfig,
        prefix: &str,
        dir: &dyn Dir,
        inventory: &dyn Inventory,
        bounds: &zeusdb_vector_core::Bounds<'_>,
    ) -> Result<Self, Error> {
        crate::persist::restore(config, prefix, dir, inventory, bounds)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use zeusdb_vector_core::Candidates;

    fn sparse(dims: &[u32], values: &[f32]) -> SparseVector {
        SparseVector {
            dims: dims.to_vec(),
            values: values.to_vec(),
        }
    }

    /// The map from a dimension to its list is priced at the table it
    /// holds. Inserted one at a time, 1,792 dimensions fill a table of
    /// 2,048 buckets, each of eight bytes of key and value and one control
    /// byte, and the 16 control bytes past the last bucket.
    #[test]
    fn the_map_from_a_dimension_to_its_list_is_priced_at_its_table() {
        let none = zeusdb_vector_core::Prepared::none;
        let mut index = PostingsIndex::new(SparseConfig::default());
        for k in 0..1_792u32 {
            index
                .insert(
                    Position(k),
                    RecordId(k),
                    sparse(&[k], &[1.0]).as_ref(),
                    none(),
                )
                .unwrap();
        }
        assert_eq!(index.distinct_dims(), 1_792);
        assert_eq!(index.heap_bytes().map, 2_048 * (8 + 1) + 16);
    }

    /// A join moves each live record's value from one dimension to another
    /// in dimension order, adding the two where a record holds both, under
    /// every policy. The lists stay sorted with their counts in step, a
    /// removed record's posting stays dead on the joined list, the lengths do
    /// not change, and a search finds what the joined vectors give. A join
    /// to a dimension no list holds makes its list. A compaction then
    /// rewrites the arena without the place a record that held both gave up.
    #[test]
    fn a_join_moves_each_value_to_the_dimension_that_takes_it() {
        let none = zeusdb_vector_core::Prepared::none;
        // Each record's vector before the joins of 5 into 3 and of 10 into
        // 12, and after them.
        type BeforeAndAfter = (
            &'static [u32],
            &'static [f32],
            &'static [u32],
            &'static [f32],
        );
        let records: [BeforeAndAfter; 9] = [
            (&[1, 5], &[1.0, 2.0], &[1, 3], &[1.0, 2.0]),
            (&[3, 5, 9], &[4.0, 1.0, 1.0], &[3, 9], &[5.0, 1.0]),
            (&[3, 7], &[2.0, 1.0], &[3, 7], &[2.0, 1.0]),
            (&[5, 6], &[3.0, 1.0], &[3, 6], &[3.0, 1.0]),
            (&[0, 5], &[1.0, 1.0], &[0, 3], &[1.0, 1.0]),
            (&[3, 5], &[1.0, 1.0], &[3], &[2.0]),
            (&[5, 8], &[2.0, 2.0], &[3, 8], &[2.0, 2.0]),
            (&[4, 5], &[1.0, 3.0], &[3, 4], &[3.0, 1.0]),
            (&[10, 11], &[1.0, 2.0], &[11, 12], &[2.0, 1.0]),
        ];
        let removed = [5u32, 6];
        for unlink in [Unlink::Strand, Unlink::Lazy, Unlink::Eager] {
            let mut index = PostingsIndex::new(SparseConfig {
                unlink,
                ..SparseConfig::default()
            });
            for (at, (dims, values, _, _)) in (0u32..).zip(records) {
                let v = sparse(dims, values);
                index
                    .insert(Position(at), RecordId(at), v.as_ref(), none())
                    .unwrap();
            }
            for at in removed {
                index.remove(Position(at)).unwrap();
            }
            let lengths: Vec<Option<f32>> =
                (0..9).map(|at| index.length_of(Position(at))).collect();
            index.join_dimension(5, 3);
            index.join_dimension(10, 12);
            index.join_dimension(5, 3);
            index.join_dimension(40, 3);
            index.join_dimension(3, 3);
            assert!(index.keys_agree(), "{unlink:?}");
            assert_eq!(
                index.postings_total,
                index.lists.iter().map(|l| l.postings.len()).sum::<usize>(),
                "{unlink:?}"
            );
            let live = || {
                (0u32..)
                    .zip(records)
                    .filter(|(at, _)| !removed.contains(at))
            };
            for (at, (_, _, dims, values)) in live() {
                let held = index.vector(Position(at)).unwrap();
                assert_eq!((held.dims, held.values), (dims, values), "{unlink:?} {at}");
            }
            let nnz: usize = live().map(|(_, (_, _, dims, _))| dims.len()).sum();
            assert_eq!(index.live_nnz, nnz, "{unlink:?}");
            let after: Vec<Option<f32>> = (0..9).map(|at| index.length_of(Position(at))).collect();
            assert_eq!(after, lengths, "{unlink:?}");
            assert_eq!((index.df(3), index.df(5)), (6, 0), "{unlink:?}");
            assert_eq!((index.df(12), index.df(10)), (1, 0), "{unlink:?}");
            for dim in [3, 5, 12] {
                let found = index
                    .search(
                        sparse(&[dim], &[1.0]).as_ref(),
                        10,
                        &Candidates::All,
                        &Budget::default(),
                    )
                    .unwrap();
                let mut page: Vec<(u32, f32)> = found
                    .items
                    .iter()
                    .map(|hit| (hit.position.0, hit.score))
                    .collect();
                page.sort_by_key(|&(at, _)| at);
                let expected: Vec<(u32, f32)> = live()
                    .filter_map(|(at, (_, _, dims, values))| {
                        let k = dims.iter().position(|&d| d == dim)?;
                        Some((at, values[k]))
                    })
                    .collect();
                assert_eq!(page, expected, "{unlink:?} dimension {dim}");
            }
            assert!(index.holds_removed_spans(), "{unlink:?}");
            index.compact();
            assert!(index.keys_agree(), "{unlink:?}: compacted");
            assert!(!index.holds_removed_spans(), "{unlink:?}: compacted");
            assert_eq!(index.forward_len(), nnz, "{unlink:?}: compacted");
            for (at, (_, _, dims, values)) in live() {
                let held = index.vector(Position(at)).unwrap();
                assert_eq!((held.dims, held.values), (dims, values), "{unlink:?} {at}");
            }
        }
    }

    /// Under the term frequency weighting a value that is not a whole
    /// number is refused and named, after the positivity rule on the same
    /// value, a whole number of any size is a count, and the dot product
    /// takes the same values.
    #[test]
    fn a_term_frequency_space_refuses_a_fraction_and_names_it() {
        let none = zeusdb_vector_core::Prepared::none;
        let mut index = PostingsIndex::new(SparseConfig {
            weighting: Weighting::BM25,
            ..SparseConfig::default()
        });
        assert!(matches!(
            index.insert(Position(1), RecordId(1), sparse(&[1, 2], &[1.0, 0.5]).as_ref(), none()),
            Err(Error::SparseValueNotWhole { index: 1, value }) if value == 0.5
        ));
        assert!(matches!(
            index.insert(
                Position(1),
                RecordId(1),
                sparse(&[1, 2], &[1.0, -0.5]).as_ref(),
                none()
            ),
            Err(Error::SparseValueNotPositive { index: 1, .. })
        ));
        assert_eq!(index.len(), 0);
        index
            .insert(
                Position(1),
                RecordId(1),
                sparse(&[1, 2], &[3.0, 1_000_000.0]).as_ref(),
                none(),
            )
            .unwrap();
        assert_eq!(index.len(), 1);
        let mut dot = PostingsIndex::new(SparseConfig::default());
        dot.insert(
            Position(1),
            RecordId(1),
            sparse(&[1, 2], &[1.0, 0.5]).as_ref(),
            none(),
        )
        .unwrap();
        assert_eq!(dot.len(), 1);
    }

    /// A declaration's `k1` past the bound on a sparse value is refused with
    /// the whole rule named, one at the bound is taken, and a load, which
    /// holds `config.json` to the rules without the bound, reads both. Every
    /// other refusal of a declaration keeps its words.
    #[test]
    fn a_k1_past_the_bound_is_refused_where_declared_and_read_where_loaded() {
        let at = Weighting::Bm25 {
            k1: SPARSE_BOUND,
            b: 0.75,
        };
        assert!(at.validate_declared().is_ok());
        for k1 in [f32::from_bits(SPARSE_BOUND.to_bits() + 1), 2e12, f32::MAX] {
            let past = Weighting::Bm25 { k1, b: 0.75 };
            assert!(past.validate().is_ok(), "{k1:e}: a load reads it");
            let declared = SparseConfig {
                weighting: past,
                ..SparseConfig::default()
            };
            assert!(declared.validate().is_ok(), "{k1:e}: a load reads it");
            assert_eq!(
                declared.validate_declared().unwrap_err().to_string(),
                format!(
                    "Term weighting parameter k1 is {k1}, and it must be finite, at least zero \
                     and at most 2^40, 1.099511627776e12"
                )
            );
        }
        assert_eq!(
            Weighting::Bm25 { k1: 2e12, b: 0.75 }
                .validate_declared()
                .unwrap_err()
                .to_string(),
            "Term weighting parameter k1 is 2000000000000, and it must be finite, at least zero \
             and at most 2^40, 1.099511627776e12"
        );
        for broken in [
            Weighting::Bm25 { k1: -1.0, b: 0.75 },
            Weighting::Bm25 {
                k1: f32::NAN,
                b: 0.75,
            },
            Weighting::Bm25 { k1: 1.2, b: 1.5 },
        ] {
            assert_eq!(
                broken.validate_declared().unwrap_err().to_string(),
                broken.validate().unwrap_err().to_string()
            );
        }
        assert!(Weighting::Dot.validate_declared().is_ok());
    }

    /// A new record's value past the bound on a sparse value is refused as
    /// past the bound before the rules a term frequency keeps, under either
    /// weighting, and the rules a load applies take the same record.
    #[test]
    fn a_new_records_value_past_the_bound_is_refused_before_the_count_rules() {
        let whole_past = 2f32.powi(41);
        for (weighting, value) in [(Weighting::BM25, whole_past), (Weighting::Dot, -whole_past)] {
            let vector = sparse(&[1, 2], &[1.0, value]);
            assert!(
                matches!(
                    weighting.validate_bounded_record(vector.as_ref()),
                    Err(Error::SparseValuePastBound { index: 1, value: held }) if held == value
                ),
                "{weighting:?}"
            );
            assert!(
                weighting.validate_record(vector.as_ref()).is_ok(),
                "{weighting:?}: a load reads it"
            );
        }
        assert!(matches!(
            Weighting::BM25.validate_bounded_record(sparse(&[1], &[0.5]).as_ref()),
            Err(Error::SparseValueNotWhole { index: 0, .. })
        ));
    }

    /// The first stored value past the bound on a sparse value is a live
    /// record's, found in position order with its place in the record's
    /// vector. A removed record's value is passed over, and an index that
    /// holds none answers none.
    #[test]
    fn the_first_value_past_the_bound_is_a_live_records() {
        let none = zeusdb_vector_core::Prepared::none;
        let mut index = PostingsIndex::new(SparseConfig {
            unlink: Unlink::Strand,
            ..SparseConfig::default()
        });
        assert_eq!(index.first_value_past_bound(), None);
        for (at, values) in [
            (1u32, [1.0f32, 2.0]),
            (2, [1.0, 3e12]),
            (3, [-5e12, SPARSE_BOUND]),
        ] {
            index
                .insert(
                    Position(at),
                    RecordId(at),
                    sparse(&[4, 9], &values).as_ref(),
                    none(),
                )
                .unwrap();
        }
        assert_eq!(index.first_value_past_bound(), Some((Position(2), 1, 3e12)));
        index.remove(Position(2)).unwrap();
        assert_eq!(
            index.first_value_past_bound(),
            Some((Position(3), 0, -5e12))
        );
        index.remove(Position(3)).unwrap();
        assert_eq!(index.first_value_past_bound(), None);
        index.compact();
        assert_eq!(index.first_value_past_bound(), None);
    }

    /// An id already held is refused, an id never held cannot be removed,
    /// and the live count and the stranded count follow every write.
    #[test]
    fn held_ids_are_refused_and_unknown_ids_cannot_be_removed() {
        let mut index = PostingsIndex::new(SparseConfig::default());
        let a = sparse(&[1, 4, 9], &[1.0, 2.0, 3.0]);
        index
            .insert(Position(1), RecordId(1), a.as_ref(), Prepared::none())
            .unwrap();
        assert!(matches!(
            index.insert(Position(1), RecordId(1), a.as_ref(), Prepared::none()),
            Err(Error::RecordAlreadyHeld { id: 1 })
        ));
        assert!(matches!(
            index.remove(Position(2)),
            Err(Error::RecordNotHeld { id: 2 })
        ));
        assert!(index.holds(Position(1)));
        assert!(!index.holds(Position(2)));
        assert_eq!(index.len(), 1);
        assert_eq!(index.stranded(), 0);

        index.remove(Position(1)).unwrap();
        assert!(!index.holds(Position(1)));
        assert_eq!(index.len(), 0);
        // Under the lazy policy a single record's three postings sit on three
        // lists of one posting each, so every list crosses the threshold at
        // once and is rewritten on the spot.
        assert_eq!(index.stranded(), 0);
        assert!(matches!(
            index.remove(Position(1)),
            Err(Error::RecordNotHeld { id: 1 })
        ));
        assert!(index.vector(Position(1)).is_none());
    }

    /// A position the index holds as removed is refused under every policy,
    /// before anything is written, so the removed record's postings stay
    /// counted dead and no search reads them as a new record's. A
    /// compaction then takes them back cleanly.
    #[test]
    fn a_removed_position_is_refused_with_nothing_written() {
        for unlink in [Unlink::Strand, Unlink::Lazy, Unlink::Eager] {
            let mut index = PostingsIndex::new(SparseConfig {
                unlink,
                ..SparseConfig::default()
            });
            // Twenty records share dimension 1, so one removal leaves that
            // list below the lazy rewrite's ten percent and its dead posting
            // on it.
            for id in 0..20u32 {
                let v = sparse(&[1, 100 + id], &[1.0, 1.0]);
                index
                    .insert(Position(id), RecordId(id + 1), v.as_ref(), Prepared::none())
                    .unwrap();
            }
            index.remove(Position(5)).unwrap();
            let before = index.layout();
            let refused = index.insert(
                Position(5),
                RecordId(21),
                sparse(&[7], &[2.0]).as_ref(),
                Prepared::none(),
            );
            assert!(
                matches!(refused, Err(Error::RecordRemoved { id: 5 })),
                "{unlink:?}: {refused:?}"
            );
            assert_eq!(index.layout(), before, "{unlink:?}: nothing is written");
            assert!(index.keys_agree(), "{unlink:?}");
            assert!(!index.holds(Position(5)), "{unlink:?}");
            assert_eq!(index.df(1), 19, "{unlink:?}");
            for dim in [1, 105, 7] {
                let found = index
                    .search(
                        sparse(&[dim], &[1.0]).as_ref(),
                        25,
                        &Candidates::All,
                        &Budget::default(),
                    )
                    .unwrap();
                assert!(
                    found.items.iter().all(|hit| hit.position != Position(5)),
                    "{unlink:?}: dimension {dim} finds the removed position"
                );
            }
            index.compact();
            assert_eq!(index.dead_postings(), 0, "{unlink:?}");
            assert!(index.keys_agree(), "{unlink:?}: compacted");
        }
    }

    /// The structure's own check holds each list's dead count to the
    /// postings on it whose position is removed, and the dead postings to
    /// the sum of the counts, so a position dropped from the dead set while
    /// its postings stay counted, or a count that drifts, fails it.
    #[test]
    fn the_keys_check_holds_the_dead_counts_to_the_lists() {
        for unlink in [Unlink::Strand, Unlink::Lazy] {
            let fresh = || {
                let mut index = PostingsIndex::new(SparseConfig {
                    unlink,
                    ..SparseConfig::default()
                });
                for id in 0..20u32 {
                    let v = sparse(&[1, 100 + id], &[1.0, 1.0]);
                    index
                        .insert(Position(id), RecordId(id + 1), v.as_ref(), Prepared::none())
                        .unwrap();
                }
                index.remove(Position(5)).unwrap();
                assert!(index.keys_agree(), "{unlink:?}");
                index
            };

            let mut revived = fresh();
            revived.dead.remove(5);
            revived.dead_records -= 1;
            assert!(!revived.keys_agree(), "{unlink:?}: a revived position");

            let mut drifted = fresh();
            let slot = drifted.slots_by_dim[&1] as usize;
            drifted.lists[slot].dead += 1;
            drifted.dead_postings += 1;
            assert!(!drifted.keys_agree(), "{unlink:?}: a list's count");

            let mut total = fresh();
            total.dead_postings += 1;
            assert!(!total.keys_agree(), "{unlink:?}: the total");
        }
    }

    /// Stranding leaves the postings and counts them, and a compaction takes
    /// them back and keeps every live record's id and vector.
    #[test]
    fn stranding_counts_dead_postings_and_compaction_reclaims_them() {
        let mut index = PostingsIndex::new(SparseConfig {
            unlink: Unlink::Strand,
            ..SparseConfig::default()
        });
        for id in 1..=10u32 {
            let v = sparse(&[1, id + 10], &[1.0, id as f32]);
            index
                .insert(Position(id), RecordId(id), v.as_ref(), Prepared::none())
                .unwrap();
        }
        for id in [2u32, 5, 9] {
            index.remove(Position(id)).unwrap();
        }
        assert_eq!(index.len(), 7);
        assert_eq!(index.stranded(), 6);
        assert_eq!(index.postings_total(), 20);
        assert_eq!(index.df(1), 7);

        index.compact();
        assert_eq!(index.stranded(), 0);
        assert_eq!(index.postings_total(), 14);
        assert_eq!(index.dead_records(), 0);
        for id in 1..=10u32 {
            let removed = [2u32, 5, 9].contains(&id);
            assert_eq!(index.holds(Position(id)), !removed);
            if !removed {
                let v = index.recover(Position(id)).unwrap();
                assert_eq!(v, sparse(&[1, id + 10], &[1.0, id as f32]));
            }
        }
        // Search still answers from the compacted lists.
        let q = sparse(&[1, 13], &[1.0, 1.0]);
        let hits = index
            .search(q.as_ref(), 3, &Candidates::All, &Budget::default())
            .unwrap();
        assert!(hits.exact);
        assert_eq!(hits.items[0].position, Position(3));
        assert_eq!(hits.items[0].score, 4.0);
    }

    /// The forward arena's ceiling, lowered on this thread for the length of
    /// a test and put back when dropped.
    pub(crate) struct Lowered(usize);

    impl Lowered {
        pub(crate) fn to(ceiling: usize) -> Self {
            Lowered(FORWARD_CEILING.with(|held| held.replace(ceiling)))
        }
    }

    impl Drop for Lowered {
        fn drop(&mut self) {
            FORWARD_CEILING.with(|held| held.set(self.0));
        }
    }

    /// A record that takes the forward arena exactly to its ceiling goes in,
    /// and one that would pass it by a nonzero is refused, naming what the
    /// arena holds, what the record carries and the ceiling, with nothing
    /// written. A removed record's span is counted until a compaction gives
    /// it back, and then the record that was refused goes in. A caller's
    /// admitted nonzeros count toward the ceiling as the arena's do.
    #[test]
    fn the_forward_arena_takes_a_record_to_its_ceiling_and_refuses_one_past_it() {
        let _lowered = Lowered::to(12);
        let mut index = PostingsIndex::new(SparseConfig::default());
        let four = |base: u32| sparse(&[base, base + 1, base + 2, base + 3], &[1.0; 4]);
        for id in 1..=3u32 {
            index
                .insert(
                    Position(id),
                    RecordId(id),
                    four(id * 10).as_ref(),
                    Prepared::none(),
                )
                .unwrap();
        }
        assert_eq!(index.forward_len(), 12, "the arena is at its ceiling");
        let refused = index
            .insert(
                Position(4),
                RecordId(4),
                sparse(&[90], &[1.0]).as_ref(),
                Prepared::none(),
            )
            .unwrap_err();
        assert!(
            matches!(
                refused,
                Error::SparseForwardFull { ref space, held: 12, admitted: 0, nnz: 1, ceiling: 12 }
                    if space.is_empty()
            ),
            "{refused:?}"
        );
        assert_eq!(index.len(), 3);
        assert_eq!(index.forward_len(), 12);
        assert!(!index.holds(Position(4)));

        index.remove(Position(2)).unwrap();
        assert_eq!(
            index.forward_len(),
            12,
            "a removed record's span stays until a compaction"
        );
        assert!(index
            .insert(
                Position(4),
                RecordId(4),
                sparse(&[90], &[1.0]).as_ref(),
                Prepared::none()
            )
            .is_err());
        index.compact();
        assert_eq!(index.forward_len(), 8);
        index
            .insert(
                Position(4),
                RecordId(4),
                four(90).as_ref(),
                Prepared::none(),
            )
            .unwrap();
        assert_eq!(index.forward_len(), 12);

        assert!(refuse_forward(8, 4, 0).is_ok());
        assert!(matches!(
            refuse_forward(8, 3, 2),
            Err(Error::SparseForwardFull {
                held: 8,
                admitted: 3,
                nnz: 2,
                ceiling: 12,
                ..
            })
        ));
    }

    /// The list stays sorted when an id arrives out of order, which the
    /// engine never does and the structure still handles.
    #[test]
    fn an_out_of_order_id_keeps_the_list_sorted() {
        let mut index = PostingsIndex::new(SparseConfig::default());
        for id in [5u32, 2, 9, 1] {
            let v = sparse(&[7], &[id as f32]);
            index
                .insert(Position(id), RecordId(id), v.as_ref(), Prepared::none())
                .unwrap();
        }
        let slot = index.slots_by_dim[&7] as usize;
        let ids: Vec<u32> = index.lists[slot].postings.iter().map(|p| p.key).collect();
        assert_eq!(ids, vec![1, 2, 5, 9]);
    }

    /// The cost is the cheaper of the two arms and grows with the query's
    /// lists.
    #[test]
    fn cost_takes_the_cheaper_arm_and_reads_the_query() {
        let mut index = PostingsIndex::new(SparseConfig::default());
        for id in 1..=2000u32 {
            let v = sparse(&[1, 2 + id % 50], &[1.0, 1.0]);
            index
                .insert(Position(id), RecordId(id), v.as_ref(), Prepared::none())
                .unwrap();
        }
        let common = sparse(&[1], &[1.0]);
        let rare = sparse(&[3], &[1.0]);
        let whole = index.cost(common.as_ref(), 10, None);
        assert!(whole.exact);
        assert!(whole.work_ns > index.cost(rare.as_ref(), 10, None).work_ns);
        // Ten admitted records are cheaper to score from the arena than a
        // scan of the common list.
        let narrow = index.cost(common.as_ref(), 10, Some(&Selectivity::exact(10)));
        assert!(narrow.work_ns < whole.work_ns);
    }

    /// Every posting stays keyed by a position the table holds a record at,
    /// each list in increasing order, through inserts in and out of order,
    /// removals under every policy, a compaction, a restore and inserts after
    /// each, and the slot count follows the largest internal id inserted.
    #[test]
    fn the_keys_follow_every_write_that_changes_the_record_table() {
        use crate::persist::{decode, encode};
        let record = |i: u32| {
            let mut dims: Vec<u32> = (0..4).map(|j| (i * 5 + j * 7) % 30).collect();
            dims.sort_unstable();
            dims.dedup();
            let values = dims.iter().map(|&d| 1.0 + (d % 3) as f32).collect();
            SparseVector { dims, values }
        };
        let at = |k: u32| 2 + k * 37;
        for unlink in [Unlink::Strand, Unlink::Lazy, Unlink::Eager] {
            let mut index = PostingsIndex::new(SparseConfig {
                unlink,
                ..SparseConfig::default()
            });
            for k in (0..120u32).rev().filter(|k| k % 4 == 1) {
                let v = record(k);
                index
                    .insert(
                        Position(at(k)),
                        RecordId(at(k)),
                        v.as_ref(),
                        Prepared::none(),
                    )
                    .unwrap();
            }
            assert!(index.keys_agree(), "{unlink:?}: out of order");
            for k in (0..120u32).filter(|k| k % 4 != 1) {
                let v = record(k);
                index
                    .insert(
                        Position(at(k)),
                        RecordId(at(k)),
                        v.as_ref(),
                        Prepared::none(),
                    )
                    .unwrap();
            }
            assert!(index.keys_agree(), "{unlink:?}: in order");
            assert_eq!(index.slot_count(), at(119) as usize + 1);
            for k in (0..120u32).filter(|k| k % 3 == 0) {
                index.remove(Position(at(k))).unwrap();
                assert!(index.keys_agree(), "{unlink:?}: removed {k}");
            }
            index.compact();
            assert!(index.keys_agree(), "{unlink:?}: compacted");
            assert_eq!(index.slot_count(), at(119) as usize + 1);
            let bounds = zeusdb_vector_core::Bounds {
                min_records: 0,
                max_records: at(119) as usize,
                max_bytes: 1 << 30,
                ids_by_position: crate::identity_positions(at(119) as usize),
            };
            let mut restored =
                decode(&encode(&index), index.config(), &bounds, "postings").unwrap();
            assert!(restored.keys_agree(), "{unlink:?}: restored");
            for index in [&mut index, &mut restored] {
                let v = record(500);
                index
                    .insert(
                        Position(at(130)),
                        RecordId(at(130)),
                        v.as_ref(),
                        Prepared::none(),
                    )
                    .unwrap();
                assert!(index.keys_agree(), "{unlink:?}: added after");
                assert_eq!(index.slot_count(), at(130) as usize + 1);
            }
            for k in 0..120u32 {
                assert_eq!(index.holds(Position(at(k))), k % 3 != 0);
                assert_eq!(restored.holds(Position(at(k))), k % 3 != 0);
            }
        }
    }

    /// A close-up moves every record held to the front in its order under
    /// every removal policy: the postings of the records removed go, every
    /// key is rewritten to the record's new position, every list stays in
    /// order, the record table, the lengths and the live set reach the
    /// records and no further, the slot count stays, and every query under
    /// both weightings answers what an index built from the same records at
    /// those positions answers, record for record.
    #[test]
    fn a_close_up_moves_every_record_and_drops_the_removed_postings() {
        let record = |i: u32| {
            let mut dims: Vec<u32> = (0..5).map(|j| (i * 11 + j * 7) % 40).collect();
            dims.sort_unstable();
            dims.dedup();
            let values = dims.iter().map(|&d| 1.0 + (d % 3) as f32).collect();
            SparseVector { dims, values }
        };
        let queries: Vec<SparseVector> = (0..6u32)
            .map(|q| sparse(&[q, 9 + q, 21 + q, 33 + q], &[1.0, 2.0, 1.0, 3.0]))
            .collect();
        // Every third position holds no sparse half, as a record without one
        // leaves it, and the internal ids beside the positions are scattered.
        let held = |k: u32| k % 3 != 2;
        let id = |k: u32| 5 + k * 1_009;
        let total = 900u32;
        for weighting in [Weighting::Dot, Weighting::Bm25 { k1: 1.2, b: 0.75 }] {
            for unlink in [Unlink::Strand, Unlink::Lazy, Unlink::Eager] {
                let config = SparseConfig {
                    weighting,
                    unlink,
                    ..SparseConfig::default()
                };
                let mut index = PostingsIndex::new(config.clone());
                for k in (0..total).filter(|&k| held(k)) {
                    let v = record(k);
                    index
                        .insert(Position(k), RecordId(id(k)), v.as_ref(), Prepared::none())
                        .unwrap();
                }
                let kept: Vec<u32> = (0..total).filter(|k| k % 5 == 1 || k % 7 == 3).collect();
                for k in (0..total).filter(|&k| held(k) && !kept.contains(&k)) {
                    index.remove(Position(k)).unwrap();
                }
                let slots = index.slot_count();

                let old_of_new: Vec<u32> = kept.clone();
                let mut new_of_old = vec![Position::NONE; total as usize];
                for (rank, &old) in old_of_new.iter().enumerate() {
                    new_of_old[old as usize] = rank as u32;
                }
                index.close_up(&old_of_new, &new_of_old);

                let label = format!("{weighting:?} {unlink:?}");
                assert!(index.keys_agree(), "{label}");
                assert_eq!(index.dead_postings(), 0, "{label}");
                assert_eq!(index.dead_records(), 0, "{label}");
                assert!(
                    index.holds_removed_spans(),
                    "{label}: the arena keeps the removed spans"
                );
                assert_eq!(index.slot_count(), slots, "{label}");
                let last = kept.iter().rposition(|&k| held(k)).unwrap() + 1;
                assert_eq!(index.extent(), last, "{label}");
                assert_eq!(index.records.capacity(), last, "{label}");
                assert_eq!(index.lengths.capacity(), last, "{label}");
                assert_eq!(
                    index.live_set.heap_bytes(),
                    last.div_ceil(64) * 8,
                    "{label}"
                );

                let mut twin = PostingsIndex::new(config.clone());
                for (rank, &k) in kept.iter().enumerate() {
                    if held(k) {
                        let v = record(k);
                        twin.insert(
                            Position(rank as u32),
                            RecordId(id(k)),
                            v.as_ref(),
                            Prepared::none(),
                        )
                        .unwrap();
                    }
                }
                assert_eq!(index.len(), twin.len(), "{label}");
                assert_eq!(index.postings_total(), twin.postings_total(), "{label}");
                assert_eq!(index.mean_length(), twin.mean_length(), "{label}");
                for dim in 0..40 {
                    assert_eq!(index.df(dim), twin.df(dim), "{label}: df of {dim}");
                }
                for rank in 0..kept.len() as u32 {
                    assert_eq!(index.holds(Position(rank)), twin.holds(Position(rank)));
                    assert_eq!(
                        index.length_of(Position(rank)),
                        twin.length_of(Position(rank)),
                        "{label}: length at {rank}"
                    );
                }
                let page = |index: &PostingsIndex, query: &SparseVector| {
                    let hits = index
                        .search(query.as_ref(), 10, &Candidates::All, &Budget::default())
                        .unwrap();
                    hits.items
                        .iter()
                        .map(|hit| (hit.position, hit.score.to_bits()))
                        .collect::<Vec<_>>()
                };
                for query in &queries {
                    assert_eq!(page(&index, query), page(&twin, query), "{label}");
                }
                let v = record(5_000);
                index
                    .insert(
                        Position(kept.len() as u32),
                        RecordId(id(total)),
                        v.as_ref(),
                        Prepared::none(),
                    )
                    .unwrap();
                assert!(index.keys_agree(), "{label}: added after");
                assert_eq!(index.slot_count(), id(total) as usize + 1);
                assert!(!twin.holds_removed_spans(), "{label}");
                index.compact();
                assert!(
                    !index.holds_removed_spans(),
                    "{label}: a compaction rewrites the arena"
                );
                assert!(index.keys_agree(), "{label}: compacted");
            }
        }
    }
}
