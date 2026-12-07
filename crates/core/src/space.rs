//! The seam every vector index sits behind.
//!
//! A collection holds one record set and one or more spaces over it, and each
//! space is an index implementing [`VectorIndex`] for one [`Kind`] of vector.
//! The trait returns a finished page and takes an admit set. It is not a
//! cursor, because a graph traversal has no order to seek in and a trait half
//! its implementors would have to fake is the wrong trait. What crosses the
//! crate boundary is a page and a predicate, and a postings index composes
//! internally however it likes.
//!
//! # The shapes
//!
//! The vector shape lives on the [`Kind`] marker rather than on the index
//! trait, because a generic associated type on the trait itself would cost
//! object safety. `Box<dyn VectorIndex<Dense>>` is an ordinary trait object,
//! and a new family of vector is a new marker, a new [`SpaceKind`] and a new
//! implementor with no change to the trait.
//!
//! # Ids and positions
//!
//! A [`RecordId`] is the collection's internal id, allocated from a counter
//! that issues no id a record has held until a `clear` removes every record
//! and sets the counter back to zero. It is the name a record has in every
//! binary artefact, and a journal's insert record carries it beside the
//! record's external id.
//!
//! A [`Position`] is where a record sits in every per-record structure, and it
//! is what crosses the seam: an index is told a record's position when it takes
//! the record, an admit set names positions, and a page names positions.
//! Positions follow internal id order, so every posting list a sparse index
//! keeps stays sorted by tail append, and a walk over positions visits the
//! records in the order a walk over internal ids visits them.
//!
//! # Cost
//!
//! [`VectorIndex::cost`] reports estimated nanoseconds rather than a count of
//! operations, because a posting visit and a distance evaluation are not the
//! same amount of work and a planner comparing raw counts across arms would
//! be wrong by the ratio between them. Each implementor multiplies its own
//! count by a unit cost it timed on itself, with a compiled-in floor for an
//! index too small to time, and nothing persists the figure, since it moves
//! with the machine and with the build.

use std::any::Any;
use std::fmt;

use crate::admit::Admit;
use crate::checksum::checksum_of;
use crate::error::Error;
use crate::storage::Dir;

// ============================================================================
// IDENTITY
// ============================================================================

/// A record's internal id.
///
/// A `u32` because a dense index addresses its nodes with one and a sparse
/// index keeps one in every posting, and because the record count a
/// collection may declare is capped far below what it can name. The
/// collection's own counter is a `usize`, so the two conversions below are
/// where the width is agreed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecordId(pub u32);

impl RecordId {
    /// The id as the collection's slot index.
    #[inline]
    pub fn slot(self) -> usize {
        self.0 as usize
    }

    /// The id of a slot the collection allocated.
    ///
    /// Saturates rather than wrapping, so a slot no `u32` can name becomes
    /// an id no index will ever hold rather than a collision with a live one.
    /// The collection refuses an id counter that large before it reaches
    /// here.
    #[inline]
    pub fn from_slot(slot: usize) -> Self {
        RecordId(u32::try_from(slot).unwrap_or(u32::MAX))
    }
}

/// A record's position, being its place in every per-record structure.
///
/// Positions follow internal id order: of two records held, the one with the
/// lower internal id has the lower position. A position is never written to
/// disk. Every structure a search reads for a record is a plain vector
/// addressed by it, and a graph node names the position of the record it was
/// inserted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Position(pub u32);

impl Position {
    /// The empty marker, being a node that holds no record or a position
    /// that holds no record.
    ///
    /// It lies past the extent of every per-record structure, so every test
    /// by position answers no for it without a check of its own: a bitmap
    /// reads its word with `get`, and a vector by position reads its entry
    /// with `get`.
    pub const NONE: u32 = u32::MAX;

    /// The position as an index into a per-record structure.
    #[inline]
    pub fn slot(self) -> usize {
        self.0 as usize
    }

    /// The position at a structure's index.
    ///
    /// Saturates rather than wrapping, so an index no `u32` can name becomes
    /// the empty marker rather than a collision with a held record.
    #[inline]
    pub fn from_slot(slot: usize) -> Self {
        Position(u32::try_from(slot).unwrap_or(Self::NONE))
    }
}

/// A cursor over the internal ids of the records a collection holds, in
/// position order, which finds the position of each id an input names in
/// increasing order.
///
/// Every artefact lists its records in increasing internal id, so a load
/// finds each record's position by stepping forward. Where the input names
/// every record the step is one comparison, and where it skips records, as a
/// space a record may leave empty does, the cursor steps past each record
/// the input skips, one at a time.
pub struct PositionWalk<'a> {
    ids: &'a [u32],
    next: usize,
}

impl<'a> PositionWalk<'a> {
    pub fn new(ids: &'a [u32]) -> Self {
        PositionWalk { ids, next: 0 }
    }

    /// The position of `id`, which is above every id asked before, or `None`
    /// where the list does not hold it.
    ///
    /// The walk steps past the ids below `id` one at a time. It only moves
    /// forward, so a pass over a list of ids in increasing order steps
    /// through the list once.
    pub fn position_of(&mut self, id: usize) -> Option<usize> {
        while let Some(&held) = self.ids.get(self.next) {
            let held = held as usize;
            if held == id {
                let at = self.next;
                self.next += 1;
                return Some(at);
            }
            if held > id {
                return None;
            }
            self.next += 1;
        }
        None
    }
}

/// The name of one space in a collection. Never empty.
///
/// The default space is a name `zeusdb_vector_hnsw` supplies, and it is an
/// ordinary name to this crate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpaceName(String);

impl SpaceName {
    /// A name a directory records, held to being not empty alone, so a load
    /// reads a space whatever folder its name names. A caller's declaration
    /// is held to [`SpaceName::declared`].
    pub fn new(name: &str) -> Result<Self, Error> {
        if name.is_empty() {
            return Err(Error::SpaceNameEmpty);
        }
        Ok(SpaceName(name.to_string()))
    }

    /// A name a caller declares, held to one folder name every system holds,
    /// since a space's artefacts are saved in the folder its name names: not
    /// empty, not `.` or `..`, with none of the characters of
    /// `FOLDER_NAME_REFUSES` and no character below U+0020, no dot or space at
    /// its end, at most `FOLDER_NAME_MAX_BYTES` bytes, and not a name Windows
    /// keeps for a device. A refusal names the first rule the name breaks, in
    /// that order.
    pub fn declared(name: &str) -> Result<Self, Error> {
        let space = SpaceName::new(name)?;
        let refused = |reason: String| Error::SpaceNameNotOneFolder {
            name: format!("'{}'", name),
            reason,
        };
        if name == "." || name == ".." {
            return Err(refused(format!("is '{}'", name)));
        }
        if let Some(held) = name.chars().find(|c| FOLDER_NAME_REFUSES.contains(c)) {
            return Err(refused(format!("holds '{}'", held)));
        }
        if name.chars().any(|c| c < ' ') {
            return Err(refused("holds a character below U+0020".to_string()));
        }
        if name.ends_with('.') {
            return Err(refused("ends in a dot".to_string()));
        }
        if name.ends_with(' ') {
            return Err(refused("ends in a space".to_string()));
        }
        if name.len() > FOLDER_NAME_MAX_BYTES {
            return Err(refused(format!("is {} bytes long", name.len())));
        }
        if keeps_for_a_device(name) {
            return Err(refused("is a name Windows keeps for a device".to_string()));
        }
        Ok(space)
    }

    /// Whether the folder this name names under `spaces/` lies outside the
    /// directory, being where the name's parts, split at `/` and at `\`,
    /// climb past the directory by `..`. A name [`SpaceName::declared`] takes
    /// never does. Both separators count on every system, since Windows
    /// reads `\` as one in a directory copied there.
    pub fn leads_outside(&self) -> bool {
        // The folder `spaces` is one level below the directory.
        let mut depth: usize = 1;
        for part in self.0.split(['/', '\\']) {
            match part {
                "" | "." => {}
                ".." => match depth.checked_sub(1) {
                    Some(up) => depth = up,
                    None => return true,
                },
                _ => depth += 1,
            }
        }
        false
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The characters Windows refuses in a file or folder name, the two
/// separators among them.
const FOLDER_NAME_REFUSES: [char; 9] = ['/', '\\', ':', '*', '?', '"', '<', '>', '|'];

/// The longest folder name every system holds, in UTF-8 bytes.
const FOLDER_NAME_MAX_BYTES: usize = 255;

/// Whether `name` is one Windows keeps for a device, alone or before an
/// extension: the part before its first dot, without the spaces at its end,
/// compared without regard to case.
fn keeps_for_a_device(name: &str) -> bool {
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(base.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    ["COM", "LPT"].iter().any(|port| {
        base.strip_prefix(port).is_some_and(|number| {
            matches!(
                number,
                "0" | "1"
                    | "2"
                    | "3"
                    | "4"
                    | "5"
                    | "6"
                    | "7"
                    | "8"
                    | "9"
                    | "\u{b9}"
                    | "\u{b2}"
                    | "\u{b3}"
            )
        })
    })
}

impl fmt::Display for SpaceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// ============================================================================
// KINDS
// ============================================================================

/// The closed set of vector families a collection can hold.
///
/// `non_exhaustive` so a crate above the collection that matches on it is
/// not broken when a family is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SpaceKind {
    Dense,
    Sparse,
}

impl SpaceKind {
    /// The family's name, as an error message spells it.
    pub fn name(self) -> &'static str {
        match self {
            SpaceKind::Dense => "dense",
            SpaceKind::Sparse => "sparse",
        }
    }
}

/// One family of vector, stated as the shape of what an index stores and
/// what it is asked.
///
/// The marker carries the shapes so `VectorIndex<K>` can name them without a
/// lifetime of its own and without an enum every implementor would have to
/// match on.
pub trait Kind: 'static + Send + Sync {
    const KIND: SpaceKind;
    /// What one record contributes to this space, borrowed.
    type Vector<'a>: Copy;
    /// What a search is asked with, borrowed.
    type Query<'a>: Copy;
    /// The owned form of a vector, which [`VectorIndex::recover`] hands back.
    type Owned;
}

/// One `f32` vector per record, and the query is one too.
pub struct Dense;

impl Kind for Dense {
    const KIND: SpaceKind = SpaceKind::Dense;
    type Vector<'a> = &'a [f32];
    type Query<'a> = &'a [f32];
    type Owned = Vec<f32>;
}

/// The largest magnitude of a sparse value that `add()` stores and `query()`
/// scores with, and the largest term weighting `k1` a declaration takes:
/// 2^40, exact in `f32`.
///
/// Within it every score a sparse space computes in `f32` stays finite. A
/// record holds fewer than 2^32 nonzeros and a collection fewer than 2^32
/// records, so a term's rarity is below 2^4.48. A dot term is at most 2^80
/// and a sum of them at most 2^113, since a running sum in `f32` is at most
/// twice the sum of its terms' magnitudes. A term weighted query value is at
/// most 2^84.5, its product with a stored count at most 2^124.5, and a sum
/// of the terms at most 2^117.5. A record's length is below 2^72.
pub const SPARSE_BOUND: f32 = 1_099_511_627_776.0;

/// The bits of the magnitude of `value`, being its bits with the sign
/// cleared, which order as the magnitudes of finite values do and above
/// every finite value's for an infinity and a NaN.
#[inline(always)]
pub fn magnitude_bits(value: f32) -> u32 {
    value.to_bits() & 0x7fff_ffff
}

/// A sparse vector as parallel dimension and value slices, sorted by
/// dimension.
#[derive(Clone, Copy, Debug)]
pub struct SparseRef<'a> {
    pub dims: &'a [u32],
    pub values: &'a [f32],
}

impl SparseRef<'_> {
    /// The rules a sparse vector has to satisfy before an index takes it.
    ///
    /// The two slices are the same length, the dimensions are strictly
    /// increasing, and every value is finite. Strictly increasing rather than
    /// sorted, because a repeated dimension would put two postings for one
    /// record on one list. What a load holds a record of a directory or a
    /// journal to; see [`SparseRef::validate_bounded`] for a new one.
    pub fn validate(&self) -> Result<(), Error> {
        if self.dims.len() != self.values.len() {
            return Err(Error::SparseVectorShape {
                dims: self.dims.len(),
                values: self.values.len(),
            });
        }
        if let Some(position) = (1..self.dims.len()).find(|&i| self.dims[i] <= self.dims[i - 1]) {
            return Err(Error::SparseDimsNotIncreasing { position });
        }
        if let Some((index, &value)) = self
            .values
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(Error::SparseValueNotFinite { index, value });
        }
        Ok(())
    }

    /// The rules of [`SparseRef::validate`], and every value at most
    /// [`SPARSE_BOUND`] in magnitude: what `add()` holds a record's sparse
    /// vector to and `query()` a sparse arm's. A value that is not finite is
    /// refused as [`SparseRef::validate`] refuses it, and a finite one past
    /// the bound as [`Error::SparseValuePastBound`].
    ///
    /// One comparison holds a value: the bits of its magnitude against the
    /// bits of the bound. The bits of a float at least zero order as its
    /// values do, and every infinity's and NaN's order above every finite
    /// value's, so the comparison refuses a NaN, an infinity and a finite
    /// value past the bound alike, and the refusal is chosen after it.
    pub fn validate_bounded(&self) -> Result<(), Error> {
        if self.dims.len() != self.values.len() {
            return Err(Error::SparseVectorShape {
                dims: self.dims.len(),
                values: self.values.len(),
            });
        }
        if let Some(position) = (1..self.dims.len()).find(|&i| self.dims[i] <= self.dims[i - 1]) {
            return Err(Error::SparseDimsNotIncreasing { position });
        }
        let within = SPARSE_BOUND.to_bits();
        if let Some((index, &value)) = self
            .values
            .iter()
            .enumerate()
            .find(|(_, value)| magnitude_bits(**value) > within)
        {
            return Err(if value.is_finite() {
                Error::SparseValuePastBound { index, value }
            } else {
                Error::SparseValueNotFinite { index, value }
            });
        }
        Ok(())
    }

    /// The number of nonzero entries.
    pub fn nnz(&self) -> usize {
        self.dims.len()
    }

    /// The sparse dot product of two dimension-sorted vectors.
    ///
    /// Accumulated in ascending dimension order, which is the order a
    /// term-at-a-time scan adds the same contributions in, so the two agree
    /// bit for bit and a page can be checked against a brute-force one on
    /// exact equality.
    pub fn dot(&self, other: SparseRef<'_>) -> f32 {
        let (a, b) = (self, other);
        let (mut i, mut j, mut sum) = (0usize, 0usize, 0f32);
        while i < a.dims.len() && j < b.dims.len() {
            match a.dims[i].cmp(&b.dims[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    sum += a.values[i] * b.values[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        sum
    }
}

/// An owned sparse vector, which is what a record carries.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseVector {
    pub dims: Vec<u32>,
    pub values: Vec<f32>,
}

impl SparseVector {
    pub fn as_ref(&self) -> SparseRef<'_> {
        SparseRef {
            dims: &self.dims,
            values: &self.values,
        }
    }
}

/// Weighted postings per record, and the query is a weighted term list.
///
/// The weights on both sides are whatever the sparse index's scoring rule
/// decided, which is how a term weighting arrives without this type changing.
pub struct Sparse;

impl Kind for Sparse {
    const KIND: SpaceKind = SpaceKind::Sparse;
    type Vector<'a> = SparseRef<'a>;
    type Query<'a> = SparseRef<'a>;
    type Owned = SparseVector;
}

// ============================================================================
// WHAT A PLANNER REASONS ON
// ============================================================================

/// How many records an admit set is expected to hold. Bounded rather than a
/// point, so a planner compares bounds against thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selectivity {
    pub min: u32,
    pub expected: u32,
    pub max: u32,
}

impl Selectivity {
    pub fn exact(n: u32) -> Self {
        Selectivity {
            min: n,
            expected: n,
            max: n,
        }
    }
}

/// What an arm says a search will cost, in estimated nanoseconds, and whether
/// the page it would produce is exact by construction.
///
/// Nanoseconds rather than a count, for the reason the module documentation
/// gives. The figure is an estimate from a unit cost the index timed on
/// itself, or from the compiled-in floor where the index is too small to
/// time, and two timed arms' figures are comparable because both are in the
/// same unit and both were timed on the same machine in the same build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub work_ns: f64,
    pub exact: bool,
}

/// Per-arm knobs an index reads and a planner may set.
///
/// Every field but `idf` is optional or defaults to off, and `idf` defaults
/// to [`IdfScope::Corpus`], so an index applies its own default where a
/// caller says nothing, which is what `ef_search` does. `ef` is a graph's
/// knob and a postings index ignores it. No index reads `fetch` or `rerank`.
///
/// `boundary_ties` asks for an exact page to keep every record tied at the
/// score of its last member rather than cutting through the tie. A caller
/// that orders equal scores by a key the index cannot see, such as an
/// external id string, needs the whole tie group to apply that rule at the
/// boundary. A traversal's page is never extended, because its order among
/// equal distances is the graph's own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub ef: Option<usize>,
    pub fetch: Option<usize>,
    /// Rerank depth per result. No index reads it: a dense index reads
    /// [`Budget::rescored`], and the caller rescores the page itself.
    pub rerank: Option<usize>,
    pub boundary_ties: bool,
    /// Whether the caller rescores every record of the page against its raw
    /// vector. An exact scan over a graph that holds codes and keeps a raw
    /// vector beside each scores the raw vector where this is set, which is
    /// the score the rescore gives, and the codes through the graph's own
    /// kernel where it is not, which is the score a traversal gives. Read by
    /// a dense index and ignored by every other.
    pub rescored: bool,
    /// Which corpus a term-weighted search takes its document frequencies
    /// from. Read by an index whose scoring rule weights terms by their
    /// rarity and ignored by every other.
    pub idf: IdfScope,
}

/// The corpus a term's rarity is measured over.
///
/// A search under a filter ranks the admitted records, and a term common
/// among them is a weak signal there however rare it is across the whole
/// index. Weighting by the admitted corpus and weighting by the whole index
/// are the same when nothing is filtered, and the admitted corpus is the
/// default. The cost is one pass over the query's postings under the admit
/// set, or over the admitted records where the set enumerates them, with a
/// test of every record besides where the set is a predicate over metadata,
/// and, where a filter admits few records, an estimate of rarity noisy
/// enough to move a page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IdfScope {
    /// The records the admit set admits.
    #[default]
    Corpus,
    /// Every live record in the index, whatever the admit set.
    Global,
}

/// Document frequencies over one corpus, for corpus-scoped term weighting.
///
/// `df` is parallel to the dimensions it was asked for, and `documents` is
/// the number of records in the corpus that the index holds a vector for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusStats {
    pub documents: usize,
    pub df: Vec<usize>,
}

/// What a score means, so a fusion can normalise and a caller can be told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreKind {
    /// Lower is better. Every dense metric reports one.
    Distance,
    /// Higher is better. A dot product over postings reports one.
    Similarity,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub position: Position,
    pub score: f32,
}

/// One arm's page, with what its scores mean.
///
/// `exact` is true when the page is exact by construction, being that every
/// admitted record that could enter it was scored and the page is the best
/// of them under the index's own tie rule, which is score and then
/// `Position`, being internal id order. A term-at-a-time scan that never touches a record sharing no
/// term with the query is still exact, because that record's score is an
/// implicit zero. A safe early termination keeps it true. Only a give-up
/// budget would set it false, and a graph traversal, whose page is
/// approximate by nature, always does.
///
/// An exact page may be shorter than `k`, since a scan never pads with
/// records that scored nothing, and it may be longer than `k` by the tie
/// group at its boundary when [`Budget::boundary_ties`] asked for that. A
/// traversal's page is returned in the traversal's own order and holds at
/// most `k`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hits {
    pub items: Vec<Hit>,
    pub kind: ScoreKind,
    pub exact: bool,
}

/// What [`VectorIndex::prepare`] hands to [`VectorIndex::insert`].
///
/// Opaque to the collection. An associated type would say this exactly and
/// would cost object safety, so it is a box the implementor downcasts, and
/// `None` for an index that plans nothing.
pub struct Prepared(Option<Box<dyn Any + Send>>);

impl Prepared {
    pub fn none() -> Self {
        Prepared(None)
    }

    pub fn new<T: Any + Send>(value: T) -> Self {
        Prepared(Some(Box::new(value)))
    }

    pub fn take<T: Any>(self) -> Option<T> {
        self.0.and_then(|b| b.downcast::<T>().ok()).map(|b| *b)
    }
}

// ============================================================================
// THE INDEX
// ============================================================================

/// What every index implements. One family of vector per implementor, fixed
/// by `K`. Returns a finished page and takes an admit set.
///
/// The collection serialises mutation, so `prepare`, `insert` and `remove`
/// are never in flight together on one index, and a search may run beside
/// any of them under whatever guard the collection holds the index behind.
pub trait VectorIndex<K: Kind>: Persist + Send + Sync {
    /// Records this index holds a vector for. The live count, not the node
    /// or posting count, so a removed record leaves it.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this index holds a vector for the record at `at`.
    ///
    /// A record may leave any space empty, so the collection asks this before
    /// it removes a record from a space, because `remove` refuses a position
    /// the index does not hold.
    fn holds(&self, at: Position) -> bool;

    /// The read-only half of an insertion. A graph descends and chooses the
    /// neighbour lists here, under the collection's read guard, which is what
    /// the two-phase graph insertion does. An index with nothing to plan
    /// returns `Prepared::none()`, which is the default.
    fn prepare(&self, id: RecordId, vector: K::Vector<'_>) -> Result<Prepared, Error> {
        let _ = (id, vector);
        Ok(Prepared::none())
    }

    /// Install one record's vector at its position `at`, with its internal
    /// id beside it, and with what `prepare` produced for it. Called under the
    /// collection's write guard, held for this call alone.
    ///
    /// A position the index already holds is refused. The collection removes a
    /// record before it re-adds one under a new id at a new position, so a
    /// second insert at one position is a caller error rather than an update.
    fn insert(
        &mut self,
        at: Position,
        id: RecordId,
        vector: K::Vector<'_>,
        prepared: Prepared,
    ) -> Result<(), Error>;

    /// Forget the record at `at`. Errs on a position the index does not hold.
    ///
    /// What the index does with the record's entries is its own business. A
    /// graph strands the node and relies on the admit set never naming the
    /// position again. A postings index may leave the postings in place and
    /// count them, and `stranded` reports what either has left behind.
    fn remove(&mut self, at: Position) -> Result<(), Error>;

    /// Entries removal has left behind and a compaction would reclaim, being
    /// stranded nodes for a graph and dead postings for a postings index.
    fn stranded(&self) -> usize {
        0
    }

    /// The stored vector, where the index keeps one it can hand back. A
    /// quantized graph holding codes alone returns `None`, and a caller that
    /// needs the vector back asks `recover`.
    fn vector(&self, at: Position) -> Option<K::Vector<'_>>;

    /// The vector as the caller would want it back, built where `vector`
    /// cannot borrow one. A quantized graph reconstructs from its codes here.
    fn recover(&self, at: Position) -> Option<K::Owned> {
        let _ = at;
        None
    }

    /// The page. `admit` is always present, and the index conjoins it with
    /// its own live set, so a caller with no filter passes a set admitting
    /// everything. The index chooses its path, which is the planner's
    /// business only through `cost`.
    fn search(
        &self,
        query: K::Query<'_>,
        k: usize,
        admit: &dyn Admit,
        budget: &Budget,
    ) -> Result<Hits, Error>;

    /// What `search` would cost for this query and `k` under an admit set of
    /// this selectivity, and whether the page would be exact.
    ///
    /// The query is here because a postings index cannot price a search
    /// without it, since the postings it will visit are the lengths of the
    /// lists the query names, and those differ from list to list. A graph
    /// ignores it and prices from `ef` and the record count.
    fn cost(&self, query: K::Query<'_>, k: usize, admitted: Option<&Selectivity>) -> Cost;

    /// Document frequencies of the dimensions named, over the records the
    /// admit set admits, and the count of admitted records this index holds
    /// a vector for. What a corpus-scoped term weighting reads.
    ///
    /// `None` from an index that keeps no postings, which is the default. A
    /// postings index handed an admit set it can neither test as a bitmap
    /// nor enumerate, being a predicate over metadata, counts the corpus by
    /// asking the set of every record it holds and of every posting of the
    /// named lists. A caller that gets `None` weights by the whole index.
    fn corpus_stats(&self, dims: &[u32], admit: &dyn Admit) -> Option<CorpusStats> {
        let _ = (dims, admit);
        None
    }
}

// ============================================================================
// PERSISTENCE
// ============================================================================

/// What a manifest records about one artefact.
///
/// `checksum` is absent for an artefact that carries its own checksums,
/// being one that streams itself and seeks back to fill its header, where
/// hashing it whole would mean reading it back off the disk, and a framed
/// one, whose frame checksums its payload. The manifest records such an
/// artefact's length alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtefactRecord {
    pub bytes: u64,
    pub checksum: Option<u64>,
}

/// Where a save records every artefact it writes, so the manifest written
/// last names what is really on disk.
pub trait Ledger {
    fn record(&mut self, name: &str, record: ArtefactRecord);
}

/// What a load reads an artefact's recorded length and digest from before it
/// parses the artefact.
pub trait Inventory {
    fn recorded(&self, name: &str) -> Option<ArtefactRecord>;
}

/// Ceilings the collection derives from its own artefacts before an index
/// sizes anything from a file it is restoring, and the positions the
/// restored entries are filed at.
///
/// `min_records` is the live record count, which a graph must hold at least
/// as many nodes as. `max_records` is the largest internal id the collection
/// has ever issued, which no restored entry may exceed. `max_bytes` bounds
/// any single allocation an artefact asks for.
///
/// `ids_by_position` is the internal id of the record at each position, in
/// increasing order, being the records the collection's mappings hold. An
/// artefact names a record by its internal id, and the restored entry is
/// filed at the position that id holds here. Every artefact lists its
/// records in increasing internal id, so each lookup is a step forward
/// through this list. An index restored on its own, with no collection
/// around it, files every id at the position it names by passing every id
/// from zero up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds<'a> {
    pub min_records: usize,
    pub max_records: usize,
    pub max_bytes: u64,
    pub ids_by_position: &'a [u32],
}

/// An index writes its own artefacts into a directory the collection owns,
/// under a prefix the collection chooses. Object safe, so a `dyn VectorIndex`
/// can be asked to save without the collection knowing its type.
pub trait Persist {
    /// Write every artefact under `prefix` into `dir`, recording each in
    /// `ledger`.
    fn write(&self, prefix: &str, dir: &dyn Dir, ledger: &mut dyn Ledger) -> Result<(), Error>;

    /// The artefact names this index would write under `prefix`, so the
    /// collection can check a directory against its inventory before parsing.
    fn artefact_names(&self, prefix: &str) -> Vec<String>;
}

/// An index restores itself. Not object safe by construction, because it
/// returns `Self`. The collection calls it on the concrete type, which is the
/// one place it names an index type to open one.
pub trait Restore: Sized {
    type Config;

    fn restore(
        config: &Self::Config,
        prefix: &str,
        dir: &dyn Dir,
        inventory: &dyn Inventory,
        bounds: &Bounds<'_>,
    ) -> Result<Self, Error>;
}

/// Write one artefact whole, for an index that holds its artefact in memory
/// before it writes it.
///
/// The artefact is durable before this returns, so a rename that moves the
/// directory into place cannot be recorded while the bytes it names are still
/// in the page cache. No digest is taken here: a framed artefact carries its
/// own payload checksum, computed as the frame is closed, so a digest here
/// would be a second pass over the buffer. A writer that records a digest in
/// the manifest computes one itself.
pub fn write_artefact(dir: &dyn Dir, name: &str, bytes: &[u8]) -> Result<(), Error> {
    dir.write(name, bytes)
}

/// Read one artefact whole and hold it to what the inventory recorded.
///
/// The length is checked first, because a file of the wrong length is not
/// the file the save wrote whatever its bytes hash to, and the digest second.
/// An artefact the inventory does not name is refused before it is read, so
/// a stray file cannot stand in for a missing one. `contents` says what the
/// artefact holds, for the message.
pub fn read_artefact(
    dir: &dyn Dir,
    name: &str,
    inventory: &dyn Inventory,
    contents: &'static str,
    max_bytes: u64,
) -> Result<Vec<u8>, Error> {
    let recorded = inventory
        .recorded(name)
        .ok_or_else(|| Error::ArtefactsMissing {
            missing: vec![name.to_string()],
            contents,
        })?;
    if recorded.bytes > max_bytes {
        return Err(Error::DecodeLengthExceeded {
            file: name.to_string(),
            bytes: usize::try_from(recorded.bytes).unwrap_or(usize::MAX),
        });
    }
    let bytes = dir.read(name)?;
    if bytes.len() as u64 != recorded.bytes {
        return Err(Error::ArtefactLengthMismatch {
            name: name.to_string(),
            actual: bytes.len(),
            recorded: recorded.bytes,
            contents,
        });
    }
    if let Some(expected) = recorded.checksum {
        let actual = checksum_of(&bytes);
        if actual != expected {
            return Err(Error::ArtefactDigestMismatch {
                name: name.to_string(),
                actual: format!("{:016x}", actual),
                expected: format!("{:016x}", expected),
                contents,
            });
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A walk answers what a binary search over the whole list answers, for
    /// ids asked in increasing order, present and absent, in runs of either,
    /// below the list's first id and past its last.
    #[test]
    fn a_walk_answers_what_a_search_of_the_whole_list_answers() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..300 {
            let len = (draw() % 60) as usize;
            let mut ids: Vec<u32> = Vec::with_capacity(len);
            let mut id = (draw() % 5) as u32;
            for _ in 0..len {
                id += 1 + (draw() % 4) as u32;
                ids.push(id);
            }
            let mut walk = PositionWalk::new(&ids);
            let top = ids.last().copied().unwrap_or(0) as usize + 3;
            let mut asked = 0usize;
            while asked <= top {
                let found = ids.binary_search(&(asked as u32)).ok();
                assert_eq!(walk.position_of(asked), found, "round {round}, id {asked}");
                asked += 1 + (draw() % 3) as usize;
            }
        }
    }

    /// A new sparse vector is held to the bound on a value's magnitude as
    /// well as to the three rules: a value at 2^40 either side of zero is
    /// taken, the next float past it and the largest float are refused as
    /// past the bound, naming the value and its place, and a value that is
    /// not finite is refused as the three rules refuse it. The three rules
    /// alone, which a load applies, take every finite value.
    #[test]
    fn a_new_sparse_vector_is_held_to_the_bound_on_its_magnitude() {
        assert_eq!(f64::from(SPARSE_BOUND), 2f64.powi(40));
        let past = f32::from_bits(SPARSE_BOUND.to_bits() + 1);
        let at = SparseRef {
            dims: &[1, 2, 3],
            values: &[SPARSE_BOUND, -SPARSE_BOUND, 1.0],
        };
        assert!(at.validate_bounded().is_ok());
        for (values, index, value) in [
            ([1.0, past, 1.0], 1usize, past),
            ([-past, 1.0, 1.0], 0, -past),
            ([1.0, 1.0, f32::MAX], 2, f32::MAX),
        ] {
            let vector = SparseRef {
                dims: &[1, 2, 3],
                values: &values,
            };
            match vector.validate_bounded() {
                Err(Error::SparseValuePastBound {
                    index: named,
                    value: held,
                }) => assert_eq!((named, held.to_bits()), (index, value.to_bits())),
                other => panic!("{values:?}: {other:?}"),
            }
            assert!(
                vector.validate().is_ok(),
                "{values:?}: the three rules take a finite value"
            );
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let vector = SparseRef {
                dims: &[4],
                values: &[value],
            };
            assert!(matches!(
                vector.validate_bounded(),
                Err(Error::SparseValueNotFinite { index: 0, .. })
            ));
            assert!(matches!(
                vector.validate(),
                Err(Error::SparseValueNotFinite { index: 0, .. })
            ));
        }
        assert_eq!(
            Error::SparseValuePastBound {
                index: 3,
                value: 2e12
            }
            .to_string(),
            "Sparse vector value at index 3 is 2e12, and a sparse space takes values of at most \
             2^40, 1.099511627776e12, in magnitude"
        );
    }

    /// The sparse rules refuse each malformed shape by name and admit a
    /// well formed vector, an empty one included.
    #[test]
    fn a_sparse_vector_is_held_to_its_three_rules() {
        let ok = SparseVector {
            dims: vec![1, 5, 9],
            values: vec![0.5, 1.0, 2.0],
        };
        assert!(ok.as_ref().validate().is_ok());
        assert!(SparseVector::default().as_ref().validate().is_ok());

        let shape = SparseRef {
            dims: &[1, 2],
            values: &[1.0],
        };
        assert!(matches!(
            shape.validate(),
            Err(Error::SparseVectorShape { dims: 2, values: 1 })
        ));

        let order = SparseRef {
            dims: &[1, 3, 3],
            values: &[1.0, 1.0, 1.0],
        };
        assert!(matches!(
            order.validate(),
            Err(Error::SparseDimsNotIncreasing { position: 2 })
        ));

        let finite = SparseRef {
            dims: &[1, 3],
            values: &[1.0, f32::NAN],
        };
        assert!(matches!(
            finite.validate(),
            Err(Error::SparseValueNotFinite { index: 1, .. })
        ));
    }

    /// The merge and a lookup-based sum agree bit for bit, which is what
    /// makes a scan's page comparable with a brute-force one on exact
    /// equality.
    #[test]
    fn the_sparse_dot_product_accumulates_in_dimension_order() {
        let a = SparseVector {
            dims: vec![0, 2, 3, 7, 11],
            values: vec![0.1, 0.7, 1.3, 0.2, 5.5],
        };
        let b = SparseVector {
            dims: vec![2, 3, 5, 11, 12],
            values: vec![0.3, 0.9, 4.0, 0.25, 1.0],
        };
        let mut expected = 0f32;
        for (dim, value) in b.dims.iter().zip(&b.values) {
            if let Ok(i) = a.dims.binary_search(dim) {
                expected += a.values[i] * value;
            }
        }
        assert_eq!(a.as_ref().dot(b.as_ref()).to_bits(), expected.to_bits());
        assert_eq!(a.as_ref().dot(SparseVector::default().as_ref()), 0.0);
    }

    /// `Prepared` hands back what it was given and nothing else.
    #[test]
    fn a_prepared_plan_downcasts_to_its_own_type_alone() {
        let prepared = Prepared::new(42u64);
        assert_eq!(prepared.take::<u64>(), Some(42));
        let prepared = Prepared::new(42u64);
        assert_eq!(prepared.take::<u32>(), None);
        assert_eq!(Prepared::none().take::<u64>(), None);
    }

    /// A space name is any non-empty string.
    #[test]
    fn a_space_name_is_never_empty() {
        assert!(matches!(SpaceName::new(""), Err(Error::SpaceNameEmpty)));
        assert_eq!(SpaceName::new("default").unwrap().as_str(), "default");
    }

    struct Manifest(HashMap<String, ArtefactRecord>);

    impl Ledger for Manifest {
        fn record(&mut self, name: &str, record: ArtefactRecord) {
            self.0.insert(name.to_string(), record);
        }
    }

    impl Inventory for Manifest {
        fn recorded(&self, name: &str) -> Option<ArtefactRecord> {
            self.0.get(name).copied()
        }
    }

    /// An artefact written through the helper reads back through the other,
    /// and a byte flipped on disk, a wrong length, a recorded length past the
    /// caller's bound and a name the manifest does not carry are each refused
    /// before parsing.
    #[test]
    fn an_artefact_round_trips_and_every_damage_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = crate::FsDir::new(tmp.path());
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        write_artefact(&dir, "a.bin", &bytes).unwrap();
        let checksum = checksum_of(&bytes);
        let mut manifest = Manifest(HashMap::new());
        manifest.record(
            "a.bin",
            ArtefactRecord {
                bytes: bytes.len() as u64,
                checksum: Some(checksum),
            },
        );
        assert_eq!(
            read_artefact(&dir, "a.bin", &manifest, "a test artefact", 1 << 20).unwrap(),
            bytes
        );

        assert!(matches!(
            read_artefact(&dir, "b.bin", &manifest, "a test artefact", 1 << 20),
            Err(Error::ArtefactsMissing { .. })
        ));
        assert!(matches!(
            read_artefact(&dir, "a.bin", &manifest, "a test artefact", 10),
            Err(Error::DecodeLengthExceeded { .. })
        ));

        let mut flipped = bytes.clone();
        flipped[500] ^= 0x40;
        std::fs::write(tmp.path().join("a.bin"), &flipped).unwrap();
        assert!(matches!(
            read_artefact(&dir, "a.bin", &manifest, "a test artefact", 1 << 20),
            Err(Error::ArtefactDigestMismatch { .. })
        ));

        std::fs::write(tmp.path().join("a.bin"), &bytes[..999]).unwrap();
        assert!(matches!(
            read_artefact(&dir, "a.bin", &manifest, "a test artefact", 1 << 20),
            Err(Error::ArtefactLengthMismatch { .. })
        ));
    }
}
