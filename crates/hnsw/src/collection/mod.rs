//! The index: its state, the locks that protect it, and every operation the
//! binding calls.
//!
//! # The two structs
//!
//! [`Collection`] is the record set and everything addressed by a record: the
//! id store holding every record's id once with the live set, the metadata
//! and its columns, the counters,
//! the training buffer, the timestamps, the mutation lock and the warning
//! flags. A [`Space`] is one vector space over those records. The dense one,
//! [`DenseSpace`], holds the graph behind its guard as a [`DenseIndex`], the
//! quantizer with its codes and calibration, the metric, the width and the
//! two graph tunables. The sparse one, [`SparseSpace`], holds a postings index
//! behind one guard. A collection holds its spaces in a list in declaration
//! order, which is the lock order, and the first is always the dense space
//! the binding declares, reached as `self.dense()`.
//!
//! Each index implements the seam in `zeusdb_vector_core`, so an insertion is
//! `prepare` under the space's read guard and `insert` under its write guard,
//! a removal is `remove`, and a search is `search` under an admit set the
//! collection builds from its live set, its columns and its metadata. The
//! collection also reaches past the seam into the dense index, as when it
//! draws a record's level ahead of the plan, strands a removed record's node,
//! trades the parts of a close-up, reads the raw vectors for the rerank rule,
//! and reads the graph through `DenseIndex::graph` for the room a record
//! takes, the rebuilds, the persistence and the statistics.
//!
//! The one path that crosses the two is training. It reads the training ids
//! from the collection, fetches their vectors through the space's graph, fits
//! the space's quantizer, writes the codes and the calibration on the space
//! and clears the buffer on the collection. The training buffer is the
//! collection's and `training_size` is the space's, which holds while one
//! space can be quantized; a second such space would need a buffer of its
//! own.
//!
//! # What lives here and what does not
//!
//! This file holds the two structs, the quantization
//! configuration and the operations that are a read of one or two guards. The
//! rest is in a child module, and a child can read the private fields because
//! it is a descendant of this one.
//!
//! | module | what it covers |
//! |---|---|
//! | `apply` | a journaled operation applied at the values its record names |
//! | `close_up_tests` | the close-up built off to the side, against the one made in place and beside searches, counts and writes |
//! | `construct` | building a collection and validating the declaration |
//! | `crash_tests` | what a killed process leaves, and what opening it recovers |
//! | `dense` | the dense index, being the value under a dense space's graph guard |
//! | `durability_tests` | the three policies, the interval thread, and what a failed commit leaves |
//! | `input` | what a vector becomes once it is out of Python |
//! | `insert` | insertion, replacement, removal, compaction, rebuild, clear |
//! | `int8_tests` | a scalar quantized space through the collection, its artefacts and its bounds |
//! | `journal_tests` | a directory and the journal beside it |
//! | `page` | one dense search's page, owned, in the shape the binding reads |
//! | `query` | a query over one or more arms, its plan and its fused page |
//! | `search` | the four paths that reach the graph, and the page they build |
//! | `stop` | the rule a panic inside a call keeps, which stops the index |
//! | `stop_tests` | a panic inside a call, and what every later call sees |
//! | `training` | fitting the codebook or the scales and rebuilding over the codes or the rows |
//! | `stats` | what the index reports about itself |
//! | `persist` | saving, backing up, loading and journaling a directory, and the accessors and setters `persistence.rs` speaks to |
//!
//! Every other child module is compiled for the tests alone.
//!
//! Nothing here names Python. The binding holds the `#[pyclass]` that wraps a
//! `Collection` by value, parses every argument into the owned Rust these
//! methods take, releases the interpreter lock around every call that may
//! wait for the mutation guard or for a writer's storage guard, and converts
//! what comes back. The error type is [`Error`] throughout, and the binding
//! maps it to an exception class.
//!
//! # Log records
//!
//! Every record emitted from this module tree carries a target under
//! `zeusdb_vector_database`, rather than `module_path!()`, which would name
//! this crate. The filter directive the binding installs and a `RUST_LOG`
//! directive both match a target by prefix, so a record carrying this crate's
//! name would fall outside both and be dropped. Each file that emits a record
//! names a target once, as `LOG_TARGET`, under
//! `zeusdb_vector_database::hnsw_index`, and its macro calls and
//! `#[instrument]` attributes pass it, with these exceptions: the records of
//! `add` and `clear`, as `ENTRY_TARGET`, and the record `search_params`
//! writes carry the parent module's target, the records of a sink's fault in
//! this file carry `zeusdb_vector_database::journal`, and the two records of
//! a failed quantization in `dense.rs` carry the insert module's target.

mod apply;
#[cfg(test)]
mod backup_tests;
#[cfg(test)]
mod bound_tests;
#[cfg(test)]
mod close_up_tests;
mod construct;
#[cfg(test)]
mod crash_tests;
mod dense;
#[cfg(test)]
mod directory_sync_tests;
#[cfg(test)]
mod directory_tests;
#[cfg(test)]
mod durability_tests;
#[cfg(test)]
mod features_tests;
#[cfg(test)]
mod finite_tests;
#[cfg(test)]
mod id_range_tests;
#[cfg(test)]
mod identity_tests;
mod input;
mod insert;
#[cfg(test)]
mod int8_tests;
#[cfg(test)]
mod journal_support;
#[cfg(test)]
mod journal_tests;
#[cfg(test)]
mod lock_tests;
#[cfg(test)]
mod mutation_tests;
#[cfg(test)]
mod numbering_tests;
#[cfg(test)]
mod overwrite_tests;
mod page;
mod persist;
pub(crate) use persist::{
    holds_a_segment, journal_beside, BoundSources, CheckpointKind, DumpOutcome,
};
#[cfg(test)]
mod persist_tests;
#[cfg(test)]
mod positions_tests;
mod query;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod read_only_tests;
#[cfg(test)]
mod repair_tests;
#[cfg(test)]
mod replay_tests;
mod search;
#[cfg(test)]
mod segment_tests;
#[cfg(test)]
mod spaces_tests;
mod stats;
mod stop;
#[cfg(test)]
mod stop_tests;
mod training;
#[cfg(test)]
mod traversal_tests;
#[cfg(test)]
mod upgrade_tests;

// The declaration rules, so that `persistence::load_config` applies the same
// ones to `config.json` that `Declaration::validate` applies to a caller's
// arguments.
pub use construct::Declaration;
pub(crate) use construct::{
    validate_index_parameters, validate_space_supports_quantization, SparseDeclaration,
};
pub(crate) use dense::{DenseIndex, DenseOpen, DenseParts, DenseRestored};
pub use insert::{Added, RebuildPlan};
pub use page::{FieldRef, HitRef, QueryHits};
pub use query::{
    AdmitShape, Arm, ArmPlan, Page, Plan, Query, QueryHit, DEFAULT_FETCH_PER_K, MAX_ARMS,
};
pub use search::SparseHits;
pub use stats::{QuantizationReport, QuantizerReport};
pub(crate) use stop::panic_words;
pub use stop::run_without_index;

use crate::journal::Durability;
use crate::locks::{MutexAt, RwLockAt};
use crate::RerankCalibration;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use tracing::{trace, warn};
use zeusdb_vector_core::{
    matches_filter, ColumnStore, Error, Filter, IdStore, Int8Codec, MetadataStore, Operation,
    OperationKind, Persist, Position, SegmentBase, Selection, SizedMap, SpaceName, SparseRef,
    SparseVector, VectorGraph, VectorIndex, Withdrawal, PQ,
};
use zeusdb_vector_sparse::{PostingsIndex, SparseConfig};
use zeusdb_vector_text::{count_record_with, TermDictionary, Tokenizer, TokenizerConfig};

/// The target every record this file emits carries. See the module
/// documentation.
const LOG_TARGET: &str = "zeusdb_vector_database::hnsw_index";

/// Records accepted by `add`, after parsing and before insertion, as
/// (external id, vector, metadata). The vector has been processed for the
/// index space already; see `Collection::process_vector_for_space`.
///
/// It holds no Python object, so it can cross the boundary the interpreter
/// lock is released across. `add` consumes it.
pub type ParsedRecords = Vec<(String, Vec<f32>, HashMap<String, Value>)>;

/// What a record hands the sparse space, where it hands anything.
///
/// A space that takes term ids takes a vector of them. A space with a text
/// layer takes the terms its tokenizer split, which the collection counts
/// into term ids and term frequencies as it inserts the record, under the
/// mutation guard, issuing an id to every term not seen before. The terms
/// travel as strings rather than as ids so that nothing between the
/// tokenizer and the insertion holds an id the dictionary issued. Ids issued
/// outside the mutation guard would be ids a `clear` could reissue: the
/// dictionary would be emptied under a caller's ids, and the caller's
/// postings would then name terms other records had been given.
#[derive(Debug, Clone, PartialEq)]
pub enum SparseHalf {
    /// Term ids and weights, on a space that takes term ids.
    Vector(SparseVector),
    /// Terms already split, on a space with a text layer. Counted under the
    /// mutation guard, so the ids are issued as the record is inserted.
    Terms(Vec<String>),
}

/// One record on its way in, with a vector for every space it fills.
///
/// The dense vector is always present, since the binding's surface declares
/// one dense space and every record fills it. The sparse half fills the
/// collection's sparse space where one is declared, and a record may leave
/// it empty. A `ParsedRecords` tuple is a record with no sparse half.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedRecord {
    pub id: String,
    pub vector: Vec<f32>,
    pub sparse: Option<SparseHalf>,
    pub metadata: HashMap<String, Value>,
}

impl From<(String, Vec<f32>, HashMap<String, Value>)> for ParsedRecord {
    fn from((id, vector, metadata): (String, Vec<f32>, HashMap<String, Value>)) -> Self {
        ParsedRecord {
            id,
            vector,
            sparse: None,
            metadata,
        }
    }
}

/// Where a mutation's record goes, once something is attached to take it.
///
/// Every durable mutation is encoded as an [`Operation`] record and handed
/// here before it runs, under `writers` and with no storage guard held but
/// the dictionary's for an interning, one `append` per record and one
/// `commit` per entry point call, an `add` committing once a segment and once
/// more for a training it sets off, so that nothing a search can see was left
/// unrecorded. A term interned for a record is handed over under the text
/// layer's dictionary guard at the moment its id is issued, so the records
/// arrive in id order. The engine holds two implementations, being
/// [`crate::JournalSink`], a write-ahead journal beside the collection's
/// directory, and the sink a collection read only carries, which takes no
/// record. A collection is built with no sink, and then the insert path skips
/// the encode and no mutation hands anything over. A collection applying
/// recorded operations back, through [`Collection::apply`], hands nothing
/// here.
///
/// Beyond what a mutation uses, the trait carries what a checkpoint asks
/// of the sink, being the sync, the sequence it has reached, the roll onto a
/// segment naming the directory once the directory holds those records, and
/// the two values a manifest records so that a directory and its records
/// are paired by content. They are on the trait rather than reached by
/// detaching the sink around the save, because detaching and attaching each
/// take the mutation guard and release it, and a mutation running in the
/// window between the save and the reattachment would land in neither the
/// directory nor the records.
pub trait OperationSink: Send + std::fmt::Debug {
    /// Take one record's bytes. Called with `writers` held on every
    /// mutation path and with the dictionary's write guard held for an
    /// interning, and with nothing else. A refusal refuses the mutation
    /// before it runs, with the error carried out to the caller, and leaves
    /// nothing of the record behind.
    fn append(&mut self, kind: OperationKind, payload: &[u8]) -> Result<(), Error>;

    /// The refusal of a process other than the one that opened the sink,
    /// which is a child forked from it, or `None` in that process. The
    /// collection asks it before any fault the sink holds, since the
    /// checkpoint a fault's words ask for is one such a child cannot take.
    /// The default answers `None`, for a sink that no process owns.
    fn forked(&self) -> Option<Error> {
        None
    }

    /// Close what was appended since the last commit and make it durable
    /// under the sink's policy, after the last record of a call and before
    /// the call mutates anything a search can see. A commit that fails
    /// withdraws those records where the sink can, and its error says what
    /// the withdrawal achieved.
    fn commit(&mut self) -> Result<(), Error>;

    /// Withdraw what was appended since the last commit, after an append of
    /// the call failed once its admission was over, and say what the
    /// withdrawal achieved. The default holds nothing to withdraw.
    fn withdraw(&mut self) -> Withdrawal {
        Withdrawal::Nothing
    }

    /// Make everything appended so far durable whatever the policy, which a
    /// checkpoint does before it records the sequence it is about to hold.
    ///
    /// The default does what [`OperationSink::commit`] does, which is right
    /// for a sink that is already durable at every commit and wrong for one
    /// that defers.
    fn sync(&mut self) -> Result<(), Error> {
        self.commit()
    }

    /// The last sequence handed over, or the first less one where nothing
    /// has been. A checkpoint records this after it syncs, and a recovery
    /// replays every record above it.
    ///
    /// A sink that carries no sequence reports zero, which is the value that
    /// means no record was ever appended.
    fn sequence_reached(&self) -> u64 {
        0
    }

    /// Go on after the checkpoint `base`, which has just committed its
    /// directory and holds every record handed over so far, and drop those
    /// records. Called after the save has committed its directory and never
    /// before.
    fn roll(&mut self, base: SegmentBase) -> Result<(), Error> {
        let _ = base;
        Ok(())
    }

    /// Delete what a load leaves until its caller has the load's report,
    /// being the segment of another save that the load passed over. Called
    /// before any mutation. The default has nothing to delete.
    fn end_load(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// The name a manifest records for this sink's file, where it has one.
    ///
    /// A sink that is not a file records nothing, and a directory saved by a
    /// collection holding one is a directory with no journal.
    fn journal_file(&self) -> Option<&str> {
        None
    }

    /// The collection this sink's records belong to, where it names one, so
    /// the manifest and the file's own header can be held against each
    /// other.
    fn journal_collection_id(&self) -> Option<u128> {
        None
    }

    /// Where this sink's file sits, where it is a file, so a checkpoint can
    /// be held to the directory the file belongs beside.
    fn journal_path(&self) -> Option<&std::path::Path> {
        None
    }

    /// The durability policy this sink keeps, where it keeps one. What a
    /// caller reads back, and nothing the collection acts on.
    fn durability(&self) -> Option<Durability> {
        None
    }

    /// The bytes of every segment this sink's journal holds, where it is a
    /// journal, so a caller can see what a replay would read.
    fn journal_bytes(&self) -> Option<u64> {
        None
    }

    /// The segments this sink's journal holds, where it is a journal.
    fn journal_segments(&self) -> Option<usize> {
        None
    }

    /// Operation records committed since the checkpoint the sink follows,
    /// which is what a replay applies, where the sink counts them.
    fn committed_operations(&self) -> Option<u64> {
        None
    }

    /// The directory this sink's collection was read from and why it cannot
    /// be written, for a sink that takes no record at all. The collection
    /// refuses every mutation, a checkpoint, a journal and a save into that
    /// directory with it.
    fn read_only(&self) -> Option<(&std::path::Path, &str)> {
        None
    }

    /// The features that make this sink's collection read only, where the
    /// directory it was read from holds features this build does not know
    /// and its manifest marks `read_only`, in name order. The collection then
    /// refuses a save into any directory and a backup as well, with
    /// [`Error::FeatureReadOnly`].
    fn read_only_features(&self) -> Option<&[String]> {
        None
    }

    /// The generation that makes this sink's collection read only, where
    /// the directory it was read from records the largest a manifest can
    /// hold. The collection then refuses every mutation, a checkpoint, a
    /// save into any directory and a backup in the words of
    /// `generation_exhausted`, since each records the next generation.
    fn read_only_generation(&self) -> Option<u64> {
        None
    }

    /// Whether this sink's collection is read only for a value its
    /// directory holds past the bound on a vector's norm or on a sparse
    /// value. The collection then
    /// refuses every mutation, a checkpoint, a save into any directory and a
    /// backup in the words of the sink's reason, since each would write that
    /// value again.
    fn read_only_bound(&self) -> bool {
        false
    }

    /// The name of the sparse space that makes this sink's collection read
    /// only, where the name leads outside the directory and the load would
    /// have written it. The collection then refuses every mutation, a
    /// checkpoint, a journal, a save into any directory and a backup into
    /// another with [`Error::SpaceNameLeadsOutside`].
    fn read_only_space_name(&self) -> Option<&str> {
        None
    }

    /// The interval policy's thread, for the tests that hold it to its
    /// lifetime and its cost. Compiled away outside them.
    #[cfg(test)]
    fn flusher_watch(&self) -> Option<crate::flusher::Watch> {
        None
    }
}

/// What the refusal of a sink that takes nothing names: the directory the
/// collection was read from, why it cannot be written, and the features,
/// the generation or the sparse space's name that make it read only where
/// those do.
pub(crate) struct Refusing {
    directory: String,
    reason: String,
    features: Option<Vec<String>>,
    generation: Option<u64>,
    bound: bool,
    space_name: Option<String>,
}

impl Refusing {
    /// What `sink` refuses with, where it takes nothing.
    fn of(sink: &dyn OperationSink) -> Option<Self> {
        let (directory, reason) = sink.read_only()?;
        Some(Refusing {
            directory: directory.display().to_string(),
            reason: reason.to_string(),
            features: sink.read_only_features().map(<[String]>::to_vec),
            generation: sink.read_only_generation(),
            bound: sink.read_only_bound(),
            space_name: sink.read_only_space_name().map(str::to_string),
        })
    }

    /// The refusal: the generation's words for a generation, the reason's
    /// own words for a value past the bound, [`Error::SpaceNameLeadsOutside`]
    /// for a sparse space's name, [`Error::FeatureReadOnly`] for features and
    /// [`Error::CollectionReadOnly`] for a medium.
    pub(crate) fn error(&self) -> Error {
        if let Some(generation) = self.generation {
            return Error::Engine(generation_exhausted(generation));
        }
        if self.bound {
            return Error::Engine(self.reason.clone());
        }
        if let Some(name) = &self.space_name {
            return Error::SpaceNameLeadsOutside { name: name.clone() };
        }
        match &self.features {
            Some(features) => Error::FeatureReadOnly {
                path: self.directory.clone(),
                features: features.clone(),
            },
            None => Error::CollectionReadOnly {
                directory: self.directory.clone(),
                reason: self.reason.clone(),
            },
        }
    }
}

/// The sink a collection hands its records to, and the fault a failed
/// commit left on it.
///
/// A commit that fails is withdrawn by the sink where it can be, so a
/// replay does not install the records the call refused. The fault stands
/// whatever the withdrawal achieved: a failed sync may also have lost
/// records of earlier calls that the device had not yet written, and a
/// mutation recorded after such a gap would replay onto a collection
/// missing what came before it. So every record is refused with the fault
/// until a checkpoint commits, which writes the collection from memory into
/// files the failure never touched and rolls the journal onto a segment
/// naming them. A checkpoint whose own sync fails leaves a fault the same
/// way, which its commit then clears.
#[derive(Debug, Default)]
pub(crate) struct SinkSlot {
    attached: Option<Box<dyn OperationSink>>,
    fault: Option<SinkFault>,
}

/// What the failure that left the fault said, being a commit's, an append's,
/// an install's or a sync's, and the sequence the sink had reached.
/// `moved` names the directory a checkpoint moved into place when the fault
/// is that checkpoint's, whose folder did not sync after the move.
#[derive(Clone, Debug)]
struct SinkFault {
    sequence: u64,
    error: String,
    moved: Option<String>,
}

impl SinkFault {
    /// The refusal every record meets while the fault stands.
    fn refusal(&self) -> Error {
        match &self.moved {
            Some(target) => Error::CheckpointNotDurable {
                target: target.clone(),
                error: self.error.clone(),
            },
            None => Error::JournalCommitFailed {
                sequence: self.sequence,
                error: self.error.clone(),
            },
        }
    }
}

impl SinkSlot {
    /// The refusal every record meets in a child forked from the process
    /// that opened the sink, and otherwise while the fault stands.
    fn refuse_if_faulted(&self) -> Result<(), Error> {
        if let Some(forked) = self.attached.as_deref().and_then(|sink| sink.forked()) {
            return Err(forked);
        }
        match &self.fault {
            Some(fault) => Err(fault.refusal()),
            None => Ok(()),
        }
    }
}

/// The journal a collection hands its records to, as a caller sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalStatus {
    /// The journal, being its directory of segments.
    pub path: std::path::PathBuf,
    /// The policy every commit keeps.
    pub durability: Durability,
    /// The sequence the checkpoint in the directory holds.
    pub checkpoint_sequence: u64,
    /// The last sequence handed to the journal, a commit's or an abort's
    /// among them.
    pub sequence_reached: u64,
    /// Operation records committed since the checkpoint.
    pub records: u64,
    /// The bytes of every segment.
    pub bytes: Option<u64>,
    /// The segments the journal holds.
    pub segments: usize,
}

impl JournalStatus {
    /// Records a replay of the journal would apply, being every operation
    /// record committed above the checkpoint's sequence.
    pub fn records_since_checkpoint(&self) -> u64 {
        self.records
    }
}

/// What a collection is, as every directory it saves records it and as a
/// caller reads it back.
///
/// `collection_id` names the collection for its life. It is drawn when the
/// collection is built, every save records it and a load takes it back, so
/// a collection and every directory it writes carry one id, and the journal
/// beside a journaled directory carries it in its header.
///
/// `generation` counts the saves the collection has committed. A new
/// collection is at 0, its first save writes 1, and every save writes one
/// more than the generation of the directory the collection last committed
/// or read. It is not the journal's sequence, which counts
/// records, restarts when `journal_to` opens a journal, and does not move
/// between two checkpoints with nothing between them.
///
/// `snapshot` names the directory the collection last committed or read.
/// Every save draws a new one, so two saves are two snapshots even of the
/// same records, and a copy of a directory carries the snapshot of the
/// directory it was copied from.
///
/// `parent` names the snapshot that directory was saved from. A copy left
/// behind by a later save is therefore the parent the later directory
/// names, and two directories naming one parent under two snapshots were
/// both saved from it.
///
/// `snapshot` is absent on a collection that has neither been saved nor
/// read from a directory that records one. `parent` is absent on a
/// collection's first save and on the first save after reading a directory
/// that records no identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The collection, for its life.
    pub collection_id: u128,
    /// The saves the collection had committed when it wrote, or read, the
    /// directory `snapshot` names.
    pub generation: u64,
    /// The directory the collection last committed or read.
    pub snapshot: Option<u128>,
    /// The snapshot that directory was saved from.
    pub parent: Option<u128>,
}

/// The words a collection refuses a save in, and every mutation where it
/// was read only for it, when the directory it was read from records
/// `generation` and that is the largest a manifest can hold.
pub(crate) fn generation_exhausted(generation: u64) -> String {
    format!(
        "This collection was read from a directory recording generation {}, the largest a \
         manifest can hold, so no save can record the one after it. No release writes that \
         generation, so the directory's manifest was edited.",
        generation
    )
}

impl Identity {
    /// The identity the next save of a collection at this one records,
    /// under the snapshot `drawn`. `None` where the generation is the
    /// largest one a manifest can hold.
    pub(crate) fn next(&self, drawn: u128) -> Option<Identity> {
        Some(Identity {
            collection_id: self.collection_id,
            generation: self.generation.checked_add(1)?,
            snapshot: Some(drawn),
            parent: self.snapshot,
        })
    }
}

/// What a caller reads of a collection's identity, and what a backup
/// returns of the copy it wrote: the four values of [`Identity`], the time
/// the manifest of the directory `snapshot` names records as its save, and
/// the journal sequence that manifest records under `identity`.
///
/// `saved_at` is `None` where `snapshot` is, or where that manifest records
/// no time `Timestamp::parse_rfc3339` reads. `sequence` is 0 where the
/// directory records none, which is every directory below format 5.0.0 and
/// every collection never saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityRecord {
    pub identity: Identity,
    /// The manifest's `saved_at`, a time `Timestamp::parse_rfc3339` reads.
    pub saved_at: Option<String>,
    /// The identity's `sequence` in that manifest.
    pub sequence: u64,
}

/// The part of [`Identity`] a save moves, with the time and the sequence the
/// directory it names records, behind one guard; see the field on
/// [`Collection`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Lineage {
    generation: u64,
    snapshot: Option<u128>,
    parent: Option<u128>,
    saved_at: Option<String>,
    sequence: u64,
}

/// Layers every graph this crate builds is created with.
///
/// It is the dump format's layer count, `NB_LAYER_MAX` in the engine's floor,
/// read from there rather than restated, because a dump written at any other
/// layer count is refused on load, so this is part of the on-disk contract
/// rather than a tuning knob.
const MAX_LAYER: usize = zeusdb_vector_core::NB_LAYER_MAX as usize;

/// The holes a collection keeps between close-ups whatever its size.
///
/// A removal leaves a hole at the position of the record it removes, which
/// costs one entry in each per-record structure until the positions are
/// closed up. A removal batch that leaves more holes than this and more than
/// the records held closes them up once it has let its guards go and before
/// the mutation returns, so after every mutation the holes number at most
/// this or the records held, whichever is more.
const HOLE_ALLOWANCE: usize = 4_096;

// What `count` calls on this thread once it has made its selection and
// before it walks, where a test set it. Nothing outside the tests sees it.
#[cfg(test)]
thread_local! {
    static COUNT_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageMode {
    #[default]
    #[serde(rename = "quantized_only")]
    QuantizedOnly,

    #[serde(rename = "quantized_with_raw")]
    QuantizedWithRaw,
}
impl StorageMode {
    pub fn from_string(s: &str) -> Result<Self, String> {
        match s {
            "quantized_only" => Ok(StorageMode::QuantizedOnly),
            "quantized_with_raw" => Ok(StorageMode::QuantizedWithRaw),
            _ => Err(format!(
                "Invalid storage_mode: '{}'. Supported: quantized_only, quantized_with_raw",
                s
            )),
        }
    }

    pub fn to_string(&self) -> &'static str {
        match self {
            StorageMode::QuantizedOnly => "quantized_only",
            StorageMode::QuantizedWithRaw => "quantized_with_raw",
        }
    }
}
/// How a scalar quantized space fits its scales.
///
/// One value today. It is an enum rather than a flag so that `quantization.json`
/// names the rule by a word a later release can add to, and so that a caller
/// reads the word back from `get_stats()` and `get_quantization_info()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Int8Scale {
    /// One scale a dimension, being the largest magnitude seen in that
    /// dimension over the training sample divided by 127, or one where that
    /// quotient is zero.
    #[serde(rename = "per_dimension")]
    PerDimension,
}

impl Int8Scale {
    /// The name `quantization_config` and `quantization.json` spell it by.
    pub const PER_DIMENSION: &'static str = "per_dimension";

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            Self::PER_DIMENSION => Some(Int8Scale::PerDimension),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Int8Scale::PerDimension => Self::PER_DIMENSION,
        }
    }
}

/// The scheme a quantized space encodes its records under, with the values
/// that scheme alone takes. What the two schemes share, being the training
/// size, its cap and the storage mode, sits beside this on
/// [`QuantizationConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantizationScheme {
    /// Product quantization: one byte a subvector, each decoded through a
    /// codebook of `2^bits` centroids fitted to the training sample.
    Pq { subvectors: usize, bits: usize },
    /// Scalar quantization: one signed byte a value, each decoded through
    /// one scale a dimension fitted to the training sample.
    Int8 { scale: Int8Scale },
}

impl QuantizationScheme {
    /// The word `quantization_config`'s `type` key and `quantization.json`'s
    /// `type` field carry.
    pub fn type_name(&self) -> &'static str {
        match self {
            QuantizationScheme::Pq { .. } => "pq",
            QuantizationScheme::Int8 { .. } => "int8",
        }
    }

    pub fn is_int8(&self) -> bool {
        matches!(self, QuantizationScheme::Int8 { .. })
    }

    /// The subvector count and the bits of a product quantized scheme, and
    /// `None` on a scalar one.
    pub fn pq_shape(&self) -> Option<(usize, usize)> {
        match self {
            QuantizationScheme::Pq { subvectors, bits } => Some((*subvectors, *bits)),
            QuantizationScheme::Int8 { .. } => None,
        }
    }

    /// The scale rule of a scalar scheme, and `None` on a product quantized
    /// one.
    pub fn int8_scale(&self) -> Option<Int8Scale> {
        match self {
            QuantizationScheme::Int8 { scale } => Some(*scale),
            QuantizationScheme::Pq { .. } => None,
        }
    }
}

/// The quantization a space was declared with.
///
/// Built through [`Declaration::quantization`] for a product quantized
/// space and [`Declaration::scalar_quantization`] for a scalar one, each of
/// which holds its values to the rules `create()` applies, or read back from
/// `quantization.json` by the loader, which holds them to the same rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub scheme: QuantizationScheme,
    pub training_size: usize,
    pub max_training_vectors: Option<usize>,
    pub storage_mode: StorageMode,
}

impl QuantizationConfig {
    pub fn is_int8(&self) -> bool {
        self.scheme.is_int8()
    }
}

/// One page of `list`, as (id, metadata) in ascending internal id, each
/// record's names in code point order.
pub type Listing = Vec<(String, BTreeMap<String, Value>)>;

/// The name of the dense space the binding declares.
///
/// An ordinary name to everything below the binding. A collection built
/// through `Declaration` always holds a dense space under it, first.
pub const DEFAULT_SPACE: &str = "default";

/// One record as `get_records` returns it: its id, its metadata with its
/// names in code point order, and its vector where one was asked for and the
/// index could supply one.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordView {
    pub id: String,
    pub metadata: BTreeMap<String, Value>,
    pub vector: Option<Vec<f32>>,
}

// ============================================================================
// THE SPACES
// ============================================================================

/// How one space is declared, as the collection reports it back.
///
/// Each variant carries the index's own configuration type, and the crate
/// root re-exports every one of them, so a caller declaring a space depends
/// on this crate alone. Adding a kind of space adds a variant here.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SpaceConfig {
    Dense(DenseConfig),
    /// A sparse space that takes term ids and weights alone.
    Sparse(SparseConfig),
    /// A sparse space with a text layer, which takes text as well.
    Text(TextConfig),
}

/// The declaration of a sparse space with a text layer, being the index's
/// own configuration and the tokenizer as a value.
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub index: SparseConfig,
    pub tokenizer: TokenizerConfig,
}

/// The declaration of a dense space, being what `create()` takes for it.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseConfig {
    pub dim: usize,
    /// The distance space, normalised to lower case: cosine, l2, l1 or dot.
    pub metric: String,
    pub m: usize,
    pub ef_construction: usize,
    pub quantization: Option<QuantizationConfig>,
}

/// One vector space over the collection's records, of whichever kind.
///
/// The dense variant is several times the sparse one, since it carries the
/// declaration and four guards where the sparse carries one, or two with a
/// text layer. The enum is
/// held once per space in a list of at most a few entries, and boxing the
/// dense variant would put an indirection on every read of the dense space,
/// which is every operation, so the size difference is accepted.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Space {
    Dense(DenseSpace),
    Sparse(SparseSpace),
}

/// A space with the name it was declared under.
pub(crate) struct NamedSpace {
    pub(crate) name: SpaceName,
    pub(crate) space: Space,
}

/// The dense vector space over the collection's records.
///
/// The graph, behind its guard as a [`DenseIndex`], the quantizer with its
/// codes and its calibration, the metric, the width and the two graph
/// tunables. Everything that would be repeated per dense space if there were
/// more than one, and nothing that would not. The record set, the metadata
/// and the training buffer are the collection's, because a record is one
/// record however many spaces hold a vector for it.
///
/// Its four locks take their ranks from the space's position in the
/// collection's declaration, so the first dense space's index guard sits at
/// `order::HNSW` and its codes guard at the rank after it, and a second
/// space's sit two ranks after those. See the order on
/// [`Collection`].
pub(crate) struct DenseSpace {
    dim: usize,
    /// The distance space, normalised to lower case: cosine, l2, l1 or dot.
    metric: String,
    /// The graph degree, written by `rebuild` and read everywhere else.
    ///
    /// An atomic rather than a plain field because `rebuild` takes `&self`, as
    /// every other mutating operation does. It is written only under
    /// `writers`, which every mutating entry point takes first, and read by
    /// the saver, the loader, the stats, the binding's `m` property, the
    /// declaration `space_configs` reports, the three rebuild paths, `clear`,
    /// `plan_rebuild` and the overgrowth warning. A search never reads
    /// it. `ef_construction` is the same for the same reason.
    m: AtomicUsize,
    ef_construction: AtomicUsize,

    // Quantization configuration and PQ instance
    quantization_config: Option<QuantizationConfig>,
    pq: Option<Arc<PQ>>,
    /// Each quantized record's codes by its id, with the buckets of the
    /// map's table kept beside it, which a removal leaves.
    pq_codes: RwLockAt<SizedMap<String, Vec<u8>>>,

    /// The scalar codec, once a scalar quantized space has fitted it, and
    /// its trained flag is this slot being filled.
    ///
    /// Empty when the space is declared, set once by `install_training` under
    /// `writers`, which the training trigger and a replay of the training's
    /// record both reach, or by the loader through the exclusive borrow it
    /// holds, and never cleared, since `clear` keeps a fitted codebook as it
    /// does for a product quantized space and nothing untrains one. A read
    /// is an atomic load, so `can_use_quantization` takes no guard on a
    /// scalar space and sits where `PQ::is_trained` sits in the order:
    /// readable under every guard, with nothing taken under it. The kernel
    /// never reads this slot. The graph holds its own `Arc` to the codec
    /// inside its distance, handed to it by `new_int8` and
    /// `restore_int8_graph`, so a search and an insertion read the scales
    /// through the index guard they already hold.
    int8: OnceLock<Arc<Int8Codec>>,

    /// What training measured about how deep this space's codes bury a true
    /// neighbour, which is what the default rerank fetch is derived from.
    ///
    /// Written once by `install_training`, with what `calibrate_rerank`
    /// measured or what a replayed training's record carries, and by the
    /// loader from `quantization.json`. `None` on an unquantized space, on a
    /// `quantized_only` one, before training, and on a space loaded from a
    /// `quantization.json` that records none. See `RerankCalibration`.
    rerank_calibration: RwLockAt<Option<RerankCalibration>>,

    /// The index, being the graph, the live set it is searched under, and the
    /// raw vector store addressed by its node indices.
    ///
    /// A read guard covers a traversal and `prepare`, the compute phase of a
    /// single record insertion. A write guard covers, among other writes,
    /// `insert`, the install phase of that insertion, a removal, and
    /// replacing the whole graph, which `compact`, `rebuild`,
    /// `rebuild_with_quantization` and the persistence rebuild each do once,
    /// as `clear` and a load from a dump do with the whole index.
    ///
    /// The insertion is what takes this lock twice for one operation, a read
    /// guard for the phase that decides and a write guard for the phase that
    /// writes. The graph is a set of slabs and a mutator takes `&mut`, so the
    /// exclusion is this lock's rather than the graph's own. See
    /// `insert_one` for the sequence and for what makes the gap between the two
    /// phases safe.
    ///
    /// **There is one copy of every raw vector and it is in here.** A raw
    /// vector is reached by `IdStore::slot_of(ext) -> DenseIndex::raw_vector`,
    /// which is one hash lookup the caller was already making and then two
    /// array reads.
    ///
    /// Which store holds the raws depends on the graph. On a raw graph they
    /// are the store the traversal scores against. On a `quantized_with_raw`
    /// graph they are a second store beside the codes, carried over node by
    /// node when training replaced the graph. On a trained `quantized_only`
    /// graph there are none.
    index: RwLockAt<DenseIndex>,

    /// When the codebook was fitted, in RFC 3339, or `None` on a space that
    /// has never trained.
    ///
    /// Stamped once, by the `add` that reaches `training_size`, and carried
    /// through a save and a load unchanged. It is the quantizer's own date, so
    /// it sits beside the quantizer rather than with the collection's
    /// creation stamp.
    ///
    /// The loader restores the stamp the directory records rather than
    /// restamping it.
    training_completed_at: RwLockAt<Option<String>>,
}

impl DenseSpace {
    /// The graph degree.
    ///
    /// **The one read of `m` in the crate**, so that `rebuild` writing it has a
    /// single place to be seen from. Acquire against the release the write
    /// makes, though every writer also holds `writers` and every reader that
    /// matters runs after it.
    pub(crate) fn m(&self) -> usize {
        self.m.load(Ordering::Acquire)
    }

    /// The construction width. The one read of it, for the reason `m` gives.
    pub(crate) fn ef_construction(&self) -> usize {
        self.ef_construction.load(Ordering::Acquire)
    }

    /// Whether the space was declared with quantization.
    pub(crate) fn has_quantization(&self) -> bool {
        self.quantization_config.is_some()
    }

    /// Whether the quantizer is fitted, being the codebook on a product
    /// quantized space and the scales on a scalar one.
    pub(crate) fn can_use_quantization(&self) -> bool {
        self.pq.as_ref().is_some_and(|pq| pq.is_trained()) || self.int8.get().is_some()
    }

    /// [`DenseSpace::can_use_quantization`] without waiting for the
    /// quantizer's lock, and `None` where a writer holds it or a panic
    /// poisoned it.
    pub(crate) fn try_can_use_quantization(&self) -> Option<bool> {
        let fitted = match &self.pq {
            Some(pq) => pq.try_is_trained()?,
            None => false,
        };
        Some(fitted || self.int8.get().is_some())
    }

    /// Whether the space was declared with scalar quantization, fitted or
    /// not.
    pub(crate) fn declares_int8(&self) -> bool {
        self.quantization_config
            .as_ref()
            .is_some_and(QuantizationConfig::is_int8)
    }

    /// The scalar codec, once fitted.
    pub(crate) fn int8_codec(&self) -> Option<&Arc<Int8Codec>> {
        self.int8.get()
    }

    /// Fill the codec slot. Refused, handing the codec back, where the slot
    /// is already filled, which no path reaches: the training trigger runs
    /// once, under `writers`, a replay of a training's record is refused where
    /// the quantizer is fitted, and the loader fills an empty collection.
    pub(crate) fn install_int8_codec(&self, codec: Arc<Int8Codec>) -> Result<(), Arc<Int8Codec>> {
        self.int8.set(codec)
    }

    /// Whether the graph scores against codes.
    ///
    /// Takes the index's read guard, so it cannot be asked by a path already
    /// holding one. The search paths ask the guard they were handed instead.
    pub(crate) fn is_quantized(&self) -> bool {
        if self.can_use_quantization() {
            let index = self.index.read().unwrap();
            return index.graph().is_quantized();
        }
        false
    }

    /// [`DenseSpace::is_quantized`] without waiting for the quantizer's lock
    /// or the index's read guard, and `None` where a writer holds one or a
    /// panic poisoned one.
    pub(crate) fn try_is_quantized(&self) -> Option<bool> {
        if self.try_can_use_quantization()? {
            return Some(self.index.try_read()?.graph().is_quantized());
        }
        Some(false)
    }

    /// Whether the storage mode keeps a raw vector beside every code.
    pub(crate) fn keeps_raw(&self) -> bool {
        self.quantization_config
            .as_ref()
            .is_some_and(|config| config.storage_mode == StorageMode::QuantizedWithRaw)
    }

    /// The declaration, as the collection reports it.
    pub(crate) fn config(&self) -> DenseConfig {
        DenseConfig {
            dim: self.dim,
            metric: self.metric.clone(),
            m: self.m(),
            ef_construction: self.ef_construction(),
            quantization: self.quantization_config.clone(),
        }
    }

    /// Install a graph the loader rebuilt, and drop the old one outside the
    /// guard, for the reason `Collection::replace_dense_graph` gives.
    ///
    /// The loader files every record at consecutive positions from the
    /// mappings before it rebuilds, and the rebuilt graph files each record
    /// at the position it holds, so there is no hole to close and the index's
    /// guard alone is taken. The metadata and the columns are restored after
    /// the graph, so the structures do not agree until the load is done.
    pub(crate) fn replace_graph(&self, new_hnsw: VectorGraph) {
        let timed = DenseIndex::time_graph(&new_hnsw);
        let old = {
            let mut index = self.index.write().unwrap();
            index.replace_graph(new_hnsw, timed)
        };
        drop(old);
    }

    /// Replace the whole index, which the loader does with the index it
    /// restored from a dump. The old graph is dropped outside the guard, for
    /// the reason `Collection::replace_dense_graph` gives.
    ///
    /// `clear` swaps the index itself rather than calling this, because it has
    /// to empty the collection's live set and the index's under one
    /// acquisition and this takes the index guard alone.
    pub(crate) fn replace_index(&self, fresh: DenseIndex) {
        let old = {
            let mut index = self.index.write().unwrap();
            std::mem::replace(&mut *index, fresh)
        };
        drop(old);
    }

    /// A fresh index over `graph` for this space, with the live set empty.
    pub(crate) fn fresh_index(&self, graph: VectorGraph) -> DenseIndex {
        DenseIndex::new(
            graph,
            &self.metric,
            self.dim,
            self.pq.clone(),
            self.keeps_raw(),
        )
    }

    /// What training measured, where it ran
    pub(crate) fn rerank_calibration(&self) -> Option<RerankCalibration> {
        *self.rerank_calibration.read().unwrap()
    }

    /// Install a calibration read back from a saved index
    pub(crate) fn set_rerank_calibration(&self, calibration: Option<RerankCalibration>) {
        *self.rerank_calibration.write().unwrap() = calibration;
    }
}

/// The sparse vector space over the collection's records.
///
/// A postings index behind one guard, at the index rank of the space's
/// position. A search runs under the read guard and an insertion, a removal
/// and a compaction under the write guard. The index keeps its own live set,
/// as the dense one does, and a record may leave this space empty.
pub(crate) struct SparseSpace {
    config: SparseConfig,
    pub(crate) index: RwLockAt<PostingsIndex>,
    /// The text layer, where the space was declared with a tokenizer.
    pub(crate) text: Option<TextLayer>,
}

impl SparseSpace {
    pub(crate) fn config(&self) -> &SparseConfig {
        &self.config
    }

    /// The declaration as the collection reports it.
    pub(crate) fn space_config(&self) -> SpaceConfig {
        match &self.text {
            Some(text) => SpaceConfig::Text(TextConfig {
                index: self.config.clone(),
                tokenizer: text.tokenizer.config(),
            }),
            None => SpaceConfig::Sparse(self.config.clone()),
        }
    }
}

/// What turns a record's text or a query's text into the term ids the
/// postings index stores.
///
/// The tokenizer runs under no guard at all. It may be the caller's own and
/// need something of the caller's to run, such as an interpreter lock, and a
/// thread holding that while it waited for a guard the tokenizing thread
/// held would wait forever; see [`Collection::tokenize`]. The dictionary
/// sits behind the space's second guard, ranked after the index's, and the
/// terms a tokenizer split travel as strings up to the guard that counts
/// them, so nothing holds an id across a gap in which a `clear` could
/// reissue it. A record's terms are counted under the dictionary's write
/// guard, released, and the vector is then inserted under the index's write
/// guard, both under `writers`, taken by `add_records` before any record's
/// terms are counted, so nothing can empty the dictionary between a
/// record's ids being issued and its postings being written. A query's
/// terms are counted under the dictionary's read guard, taken after the
/// index's read guard and held with it until the page is made, so nothing
/// can empty the dictionary between a query's ids being counted and its
/// postings being searched; a record interning a new term waits for such a
/// query there, as it would at the record set's guard directly after. The
/// tokenizer runs before `writers` is taken, so a tokenizer that needs the
/// caller's lock costs the mutation guard nothing.
pub(crate) struct TextLayer {
    pub(crate) tokenizer: Arc<dyn Tokenizer>,
    pub(crate) dictionary: RwLockAt<TermDictionary>,
}

// ============================================================================
// THE COLLECTION
// ============================================================================

/// The record set, with its vector spaces over it.
///
/// # Lock acquisition order
///
/// Every path that holds two of these guards at once acquires them in this
/// order, top to bottom. Releasing may happen in any order.
///
/// ```text
/// ids < [space 0 index < space 0 codes < space 1 index < ...]
///     < vector_metadata < columns < training_ids < metadata
///     < id_counter < vector_count
/// ```
///
/// A second space's guards sit after the first space's index and codes
/// guards, so a search over two spaces takes both between the id store and
/// the metadata, in declaration order.
///
/// **This order is checked rather than believed.** Every lock below, and every
/// lock on a space, is a [`RwLockAt`] or a [`MutexAt`] given its rank at
/// construction, and on a debug build each acquisition asserts that the
/// thread holds none of the same lock and nothing that comes after it in the
/// order. See [`crate::locks`] for what that catches, what it costs and what
/// it misses. In release the wrappers are the standard types by another
/// name. A rank is a number and the registry does not care which struct
/// holds the lock, so which struct holds a field changes nothing it checks.
///
/// `columns` sits directly below `vector_metadata` because every path that
/// writes one writes the other, and a filtered search holds both: the columns
/// to decide which records match and the metadata to fill the page it returns.
///
/// This exists because search and mutation overlap. A search holds the id
/// store for its whole traversal and reads the graph under it, so a removal
/// taking the graph before the id store would deadlock against it on the
/// first interleaving that lands.
///
/// One further rule, which the order alone does not express. No path forks to
/// rayon while holding a write guard. Mutations are serialised against each
/// other by `writers`, so a read guard held across a fork can only ever be
/// blocked by that one writer, and a fork under a write guard is exactly the
/// case where the pool's workers can all end up waiting on the forking thread.
///
/// Five locks sit outside the order besides the three the next paragraph
/// places. `writers` is taken by the mutating operations before any guard and
/// never by an internal helper; see the field. `rerank_calibration`,
/// `training_completed_at` and `created_at` are never held together with any
/// guard of the order: a training and a replay of its record write the first
/// two with `writers` held and nothing else, the loader writes all three with
/// nothing held, and every reader takes them alone. `generated_ids` is held
/// across nothing. The registry ranks `writers` above everything and the
/// other four below every guard of the order, which is the half of that claim
/// a rank can state. The locks inside `PQ` are leaves, since nothing in
/// `pq.rs` can name an index guard, so they may be taken under any of the
/// above but no index guard may be taken under them, which no path does.
///
/// `sink` is a leaf, below every rank above. A mutation takes it with
/// `writers` held and nothing else, and an interning takes it with the
/// dictionary's write guard held, so anything may be held while it is taken
/// and nothing is taken under it. `journal_sequence` and `lineage` rank
/// below it, and each is taken alone.
///
/// Taking the same guard twice on one thread is forbidden even for reads.
/// A reader queues behind a waiting writer, so a second read on the thread
/// already holding one deadlocks the moment a writer lands between them. The
/// registry asserts this on every acquisition in a debug build, so it fires in
/// an ordinary single threaded test rather than waiting for a writer to land in
/// the window.
pub struct Collection {
    /// The vector spaces, in declaration order, which is their lock order.
    /// The first is always the dense space the binding declares; see
    /// [`Collection::dense`].
    spaces: Vec<NamedSpace>,

    /// The record count declared at creation.
    ///
    /// A capacity hint rather than a cap. It sized the column store's
    /// reservation and the graph's, it selected the default `m`, and it is
    /// what the overgrowth warning compares the live count against. It is the
    /// collection's declaration rather than the space's because it is a count
    /// of records, and a second space would be sized from the same number.
    /// An atomic because `rebuild` rewrites it through `&self`.
    expected_size: AtomicUsize,

    // Index-level metadata (simple, infrequently accessed)
    metadata: MutexAt<HashMap<String, String>>,

    /// Every record's metadata, indexed by position. See
    /// [`MetadataStore`] for what a record with and without fields costs.
    vector_metadata: RwLockAt<MetadataStore>,

    /// One column per field declared at `create()`, addressed by position.
    ///
    /// **This is what a filtered search reads instead of walking every
    /// record.** A filter naming only declared fields compiles to a bitmap over
    /// positions, which both the exact scan and the graph traversal consume,
    /// and `vector_metadata` is then read only for the records the page
    /// returns. A filter naming an undeclared field cannot be answered here.
    /// Where the declared fields still bound which records could match, the
    /// metadata is read for those alone; where they bound nothing, and on an
    /// index with no declaration, it falls back to the walk.
    ///
    /// It supplements the metadata store rather than replacing it. `get_records`,
    /// `list`, the result page and the saver all read the store, and a column
    /// store is the wrong shape to reassemble a record from. What the columns
    /// hold is a code per record and one copy of each distinct value, so a
    /// declared field with few distinct values costs four bytes a record. A
    /// declared field whose value differs on every record is held in full a
    /// second time; see `columns::Column`.
    columns: RwLockAt<ColumnStore>,

    /// Set once a filtered search has warned that it named a field this index
    /// did not declare, so the warning fires once rather than per search.
    ///
    /// Silent on an index that declared nothing, because there the walk is not
    /// a surprise: it is what the index has always done and what its
    /// declaration asked for.
    undeclared_filter_warned: AtomicBool,

    /// Every record's external id, held once, with the position it
    /// resolves to and the live set as bits. The record set: every
    /// insertion path writes it, removal keys on it, and `len`, `contains`,
    /// `list` and `count` all read it. Its extent is the position the next
    /// record takes. See [`IdStore`].
    ///
    /// **The live set is what a filtered search checks its selection
    /// against.** The dense index keeps its own copy, maintained on the same
    /// writes, and the traversal runs under that one; this one is what a
    /// debug build checks it against, see [`Collection::positions_agree`].
    ids: RwLockAt<IdStore>,

    id_counter: MutexAt<usize>,

    /// The counter behind a generated external id, being `vec_N`.
    ///
    /// **Separate from `id_counter`, and it is not reset by `clear`.**
    /// `clear` resets `id_counter` deliberately, because nothing is left for a
    /// reissued internal id to collide with, and an index cleared and refilled
    /// repeatedly would otherwise spend its internal ids up to
    /// `MAX_INTERNAL_ID`. A reset of this one would hand out `vec_1` a second
    /// time, so an external reference to the first record would name a
    /// different one and nothing would say so.
    ///
    /// This one never goes backwards and follows every `vec_N` a record takes,
    /// by `follow_generated_id`, and a generated id that a record installed
    /// since it was issued, or a record of the same call, names is moved past
    /// under the mutation guard, by `add_generated_records`, so a generated id
    /// never names a record the index holds, across a save and a load and a
    /// replay of its journal. See `config.json`'s `generated_ids`.
    ///
    /// A generated id takes no internal one: `generate_id` reads and moves
    /// this counter alone.
    generated_ids: MutexAt<usize>,
    vector_count: MutexAt<usize>, // Reported by `get_stats` as `total_vectors`

    /// Serialises the mutating operations against each other, not against reads.
    ///
    /// The mutating operations' internals are not written to interleave with
    /// each other. Id allocation, the training trigger and the overwrite path
    /// each read state and then act on it, so two of them in flight would
    /// race. No search takes this guard, so searches run throughout.
    ///
    /// Held by the operations the binding calls, `add_metadata` among them,
    /// and by `save`, which holds it across all four of its phases, so every
    /// mutation of what a save writes is ordered against every other. An
    /// internal caller reaching a mutating helper is already inside the
    /// guard, so the helpers never take it and cannot deadlock against the
    /// caller that owns it. An operation whose body may close the positions
    /// up holds it through `insert::MutationGuard`, which drops what the
    /// close-up replaced once the guard is let go.
    writers: MutexAt<()>,

    /// Where every mutation's record goes, once something is attached, and
    /// the fault a failed commit left; see [`OperationSink`] and
    /// [`SinkSlot`]. Empty on every collection this crate builds, so the
    /// insert path encodes nothing and no mutation waits on anything.
    /// Attached and detached under `writers`, so whether a batch is
    /// recorded is settled before its first record is admitted.
    sink: MutexAt<SinkSlot>,

    /// The collection this is, drawn once when it is built and carried for
    /// its life; see [`Identity`].
    ///
    /// Every save records it in `manifest.json`, and a journaled
    /// collection's journal carries it in its own header too, so a journal
    /// from another index is refused by content rather than by name. A load
    /// takes it from the manifest's identity where the manifest records one
    /// and from its journal record where only that does, and keeps the one
    /// drawn at assembly where neither does. The next save records that one,
    /// so such a directory is named from its next save on.
    ///
    /// Not a lock. It is drawn once when the collection is built and
    /// replaced once, through an exclusive borrow, by a load that reads one
    /// from a manifest, both before the collection is shared with anything.
    collection_id: u128,

    /// The sequence the checkpoint in the collection's directory holds.
    ///
    /// Zero on a collection that has never been journaled and on one whose
    /// journal has had no record appended. A checkpoint syncs the sink,
    /// writes the sequence the sink had reached here, and the manifest
    /// records it, so a recovery replays every record above it and skips
    /// every record at or below it. A checkpoint whose save fails puts back
    /// the sequence it replaced.
    journal_sequence: MutexAt<u64>,

    /// The generation, snapshot and parent of the directory this collection
    /// last committed or read; see [`Identity`].
    ///
    /// Written by a save once its directory is committed, so a save that
    /// fails leaves it where it was, and by a load from the manifest it
    /// read. Read by the save that writes the next manifest, under
    /// `writers`, and by [`Collection::identity`].
    lineage: MutexAt<Lineage>,

    // ID-based training collection
    training_ids: RwLockAt<Vec<String>>, // Just IDs, not vectors
    training_threshold_reached: AtomicBool, // Atomic flag for safety

    /// Timestamp when the index was created, in RFC 3339.
    ///
    /// Restored from `manifest.json` by the loader. `new_empty` stamps
    /// `Timestamp::now()` because it has nothing better to start from, and the
    /// loader writes the time it restores over it.
    created_at: RwLockAt<String>,

    /// Set once the index has warned that it holds materially more records than
    /// `expected_size` declared, so the warning fires once rather than on every
    /// subsequent `add`, until `clear` or a rebuild naming `expected_size`
    /// clears it.
    overgrowth_warned: AtomicBool,

    /// What stopped the index, set once by the first call that panicked
    /// inside it, after which every call made through [`Collection::run`] is
    /// refused. See the `stop` module.
    stopped: OnceLock<stop::Stop>,
}

impl Collection {
    /// The dense space, which is always the first declared.
    ///
    /// The binding's surface declares one dense space and reaches it through
    /// this, so every operation that reads the graph, the quantizer or the
    /// width reads this space's.
    pub(crate) fn dense(&self) -> &DenseSpace {
        match &self.spaces[0].space {
            Space::Dense(dense) => dense,
            Space::Sparse(_) => unreachable!("the first space is the dense one by construction"),
        }
    }

    /// The dense space, for the loader's setters.
    pub(crate) fn dense_mut(&mut self) -> &mut DenseSpace {
        match &mut self.spaces[0].space {
            Space::Dense(dense) => dense,
            Space::Sparse(_) => unreachable!("the first space is the dense one by construction"),
        }
    }

    /// Whether the positions, the records and the nodes agree across every
    /// per-record structure, which every write keeps true and a debug build
    /// checks after a close-up, a load and an applied record, and where
    /// `compact` reads the structures together. `get_stats` checks all of it
    /// but the bound on holes.
    ///
    /// One walk over every position and every node. Every record held has
    /// one position below the extent and none shares one. The id store, the
    /// dense index's `node_at` and the column store hold one set of positions,
    /// and the sparse space's live records lie inside it. Each position held
    /// names a node that names it back, and their internal ids rise with the
    /// positions. Every other node is stranded, and the flag the unfiltered
    /// search reads says whether any is. A hole holds no metadata, no node and
    /// no column entry. `node_at` and the id store reach the extent, every
    /// other structure reaches no further, and the extent is within the
    /// graph's nodes. The holes number at most [`HOLE_ALLOWANCE`] or the
    /// records held, whichever is more. The id store's table names each
    /// record held once, and the sparse space's keys are positions it holds,
    /// each list in order.
    ///
    /// Taken in the declared order, the id store, the index, the sparse
    /// index, the metadata, then the columns. The bound on holes holds once
    /// every mutation is done, so this is the check for a caller holding
    /// `writers`; a reader holding none asks
    /// [`Collection::positions_agree_any_holes`].
    pub(crate) fn positions_agree(&self) -> bool {
        self.positions_agree_with(true)
    }

    /// Whether the dense space's graph holds its own structure, with the
    /// first rule it breaks where it does not; see
    /// `VectorGraph::structure_holds`.
    #[cfg(test)]
    pub(crate) fn structure_holds(&self) -> Result<(), String> {
        self.dense().index.read().unwrap().graph().structure_holds()
    }

    /// [`Collection::positions_agree`] with the holes left unbounded, for a
    /// reader that holds no `writers`, which `get_stats` is. A removal batch
    /// lets its guards go before its close-up builds its copies, so such a
    /// reader can land between the batch and the swap, where the holes pass
    /// the bound by design. Every other check still holds there, since the
    /// copies are made off to the side and swapped in whole.
    pub(crate) fn positions_agree_any_holes(&self) -> bool {
        self.positions_agree_with(false)
    }

    /// The walk both checks make, the bound on holes held where `bounded`.
    fn positions_agree_with(&self, bounded: bool) -> bool {
        let ids = self.ids.read().unwrap();
        let index = self.dense().index.read().unwrap();
        let sparse = self.sparse().map(|space| space.index.read().unwrap());
        let metadata = self.vector_metadata.read().unwrap();
        let columns = self.columns.read().unwrap();
        let extent = ids.extent();
        let node_at = index.node_at();
        let graph = index.graph();
        if node_at.len() != extent
            || metadata.extent() > extent
            || columns.extent() > extent
            || sparse
                .as_ref()
                .is_some_and(|sparse| sparse.extent() > extent)
            || extent > graph.nb_points()
            || extent >= 1 << 31
        {
            return false;
        }
        let mut held = 0usize;
        let mut last_id: Option<usize> = None;
        for (at, &node) in node_at.iter().enumerate() {
            let named = ids.contains_slot(at);
            if named != (node != Position::NONE) {
                return false;
            }
            if columns.is_declared() && columns.holds(at) != named {
                return false;
            }
            if !named {
                if metadata.get(at).is_some() {
                    return false;
                }
                continue;
            }
            held += 1;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a position, below MAX_INTERNAL_ID, refused at admit and at load"
            )]
            if graph.record_of_at(node) != at as u32 {
                return false;
            }
            let id = graph.origin_id_at(node);
            if last_id.is_some_and(|last| id <= last) {
                return false;
            }
            last_id = Some(id);
        }
        let sparse_within = sparse.as_ref().is_none_or(|sparse| {
            sparse.keys_agree() && sparse.live_set().count_and(ids.live()) == sparse.len()
        });
        held == ids.len()
            && held == index.len()
            && (!bounded || extent - held <= HOLE_ALLOWANCE.max(held))
            && ids.table_agrees()
            && index.numbering_agrees()
            && columns.tracks(held)
            && sparse_within
    }

    /// Every record's internal id and external id, in increasing internal
    /// id, which is position order. The internal id is the one the record's
    /// node was inserted under, so this is what every artefact names the
    /// record by.
    #[cfg(test)]
    pub(crate) fn internal_ids(&self) -> Vec<(usize, String)> {
        let ids = self.ids.read().unwrap();
        let index = self.dense().index.read().unwrap();
        ids.iter()
            .filter_map(|(at, id)| {
                index
                    .internal_id_at(at)
                    .map(|internal| (internal, id.to_string()))
            })
            .collect()
    }

    /// The internal id the record under `id` holds, where it is held.
    #[cfg(test)]
    pub(crate) fn internal_id_of(&self, id: &str) -> Option<usize> {
        let ids = self.ids.read().unwrap();
        let index = self.dense().index.read().unwrap();
        ids.slot_of(id).and_then(|at| index.internal_id_at(at))
    }

    /// Bring the dense index's live set into step with the id store, which
    /// the loader does after it restores the mappings or replaces the graph.
    ///
    /// Taken in the declared order, the id store then the index, even though
    /// the loader holds `&mut self` and nothing else can be running.
    pub(crate) fn sync_dense_live(&self) {
        let ids = self.ids.read().unwrap();
        let mut index = self.dense().index.write().unwrap();
        index.set_live(ids.slots());
    }

    /// The sparse space, where one was declared.
    pub(crate) fn sparse(&self) -> Option<&SparseSpace> {
        self.sparse_named().map(|(_, space)| space)
    }

    /// The sparse space with the name it was declared under, where one was
    /// declared. The name is the directory the space's artefacts are saved
    /// under.
    pub(crate) fn sparse_named(&self) -> Option<(&SpaceName, &SparseSpace)> {
        self.spaces.iter().find_map(|named| match &named.space {
            Space::Sparse(sparse) => Some((&named.name, sparse)),
            Space::Dense(_) => None,
        })
    }

    /// The sparse space's name where it leads outside the directory a save
    /// writes, by [`SpaceName::leads_outside`]. A name a declaration takes
    /// never does, so a collection holds one only where its directory
    /// recorded it.
    pub(crate) fn space_name_leading_outside(&self) -> Option<String> {
        self.sparse_named()
            .filter(|(name, _)| name.leads_outside())
            .map(|(name, _)| name.as_str().to_string())
    }

    /// `error` with the sparse space named in it, where it is a refusal the
    /// sparse index gave with the space left for its caller to name.
    pub(crate) fn sparse_refusal_named(&self, error: Error) -> Error {
        let name = || {
            self.sparse_named()
                .map_or_else(String::new, |(name, _)| name.as_str().to_string())
        };
        match error {
            Error::SparseForwardFull {
                held,
                admitted,
                nnz,
                ceiling,
                ..
            } => Error::SparseForwardFull {
                space: name(),
                held,
                admitted,
                nnz,
                ceiling,
            },
            Error::SparseRecordUnmapped { id, .. } => {
                Error::SparseRecordUnmapped { space: name(), id }
            }
            other => other,
        }
    }

    /// The prefix a sparse space's artefacts are written under, being
    /// `spaces/<name>/`.
    pub(crate) fn space_prefix(name: &SpaceName) -> String {
        format!("spaces/{}/", name)
    }

    /// The name of a text layer's dictionary artefact under `prefix`.
    pub(crate) fn dictionary_name(prefix: &str) -> String {
        format!("{prefix}terms.zdbdict")
    }

    /// Every artefact the sparse space writes, in the order it writes them,
    /// for the manifest's inventory. Empty where no sparse space is declared.
    pub(crate) fn space_artefact_names(&self) -> Vec<String> {
        let Some((name, space)) = self.sparse_named() else {
            return Vec::new();
        };
        let prefix = Self::space_prefix(name);
        let mut names = space.index.read().unwrap().artefact_names(&prefix);
        if space.text.is_some() {
            names.push(Self::dictionary_name(&prefix));
        }
        names
    }

    /// The text layer, where the sparse space has one. Refused where the
    /// collection declares no sparse space, or one that takes term ids
    /// alone, in that order.
    pub(crate) fn text_layer(&self) -> Result<&TextLayer, Error> {
        let space = self.sparse().ok_or(Error::NoSparseSpace)?;
        space.text.as_ref().ok_or(Error::NoTextLayer)
    }

    /// The terms the text layer's dictionary holds, and zero where the
    /// collection has no text layer. A segment of `add` reads it before and
    /// after its admission, to know whether it interned a term.
    pub(crate) fn interned_terms(&self) -> usize {
        self.text_layer()
            .map_or(0, |layer| layer.dictionary.read().unwrap().len())
    }

    /// Every term of `text` as the sparse space's tokenizer hands them over,
    /// in order and repeats included, an empty term dropped.
    ///
    /// **Under no guard.** The tokenizer may be the caller's own and need
    /// something of the caller's to run, such as an interpreter lock. A
    /// thread holding that lock while it waited for the dictionary's guard,
    /// and a thread holding the dictionary's guard while its tokenizer
    /// waited for the lock, would wait for each other forever, so the
    /// engine never runs a tokenizer with a guard held: this takes none,
    /// and the terms collected here are counted under the dictionary's
    /// guard afterwards, by `add_records` for a record's
    /// [`SparseHalf::Terms`] and by a query for a text arm.
    ///
    /// A failure of the tokenizer itself comes back as the tokenizer
    /// returned it. Refused where the collection declares no sparse space,
    /// or one that takes term ids alone.
    pub fn tokenize(&self, text: &str) -> Result<Vec<String>, Error> {
        let layer = self.text_layer()?;
        zeusdb_vector_text::tokenize(&*layer.tokenizer, text)
    }

    /// Count one record's terms, as [`Collection::tokenize`] handed them
    /// over, into the sparse space's term ids and term frequencies, issuing
    /// an id to every term not seen before, under the dictionary's guard
    /// taken alone.
    ///
    /// Reached from the insert path's admission alone, under `writers`, so a
    /// term id is issued only while the mutation guard is held and the
    /// record's postings are written under the same hold. There is
    /// deliberately no public way to count terms outside it: a caller
    /// holding ids across a gap in the guard would hold ids a `clear` in
    /// that gap could reissue. Refused where the collection declares no
    /// sparse space, or one that takes term ids alone.
    ///
    /// Every term given an id here is handed to the sink as an
    /// [`Operation::Intern`] naming the id it is about to take, under the
    /// dictionary's guard and before the term is interned, so the records
    /// arrive in id order and each precedes the insert whose sparse half
    /// carries the id. A sink that refuses the record refuses the count with
    /// the term not interned, so the dictionary holds no term a replay of the
    /// records cannot reach.
    fn count_record_terms(&self, terms: &[String]) -> Result<SparseVector, Error> {
        let layer = self.text_layer()?;
        let mut dictionary = layer.dictionary.write().unwrap();
        count_record_with(&mut dictionary, terms, |term_id, term| {
            self.record(|| Operation::Intern {
                term_id,
                term: term.to_string(),
            })
        })
    }

    // ------------------------------------------------------------------
    // The seam
    // ------------------------------------------------------------------

    /// Attach the sink every mutation from now on hands its records to,
    /// returning the one it replaces. Under `writers`, so no batch is half
    /// recorded.
    pub fn attach_sink(&self, sink: Box<dyn OperationSink>) -> Option<Box<dyn OperationSink>> {
        let _writers = self.writers.lock().unwrap();
        self.attach_sink_locked(sink)
    }

    /// [`Collection::attach_sink`] with `writers` already held, for a caller
    /// that attaches and checkpoints under one hold so nothing mutates
    /// between the two. A fault the replaced sink left goes with it.
    pub(crate) fn attach_sink_locked(
        &self,
        sink: Box<dyn OperationSink>,
    ) -> Option<Box<dyn OperationSink>> {
        let mut slot = self.sink.lock().unwrap();
        slot.fault = None;
        slot.attached.replace(sink)
    }

    /// The collection's id, which every directory it saves records and the
    /// journal beside a journaled one carries. See the field.
    pub fn collection_id(&self) -> u128 {
        self.collection_id
    }

    /// Take the id a directory's manifest recorded, so a collection loaded
    /// from a directory is the collection the directory names.
    pub(crate) fn set_collection_id(&mut self, id: u128) {
        self.collection_id = id;
    }

    /// What this collection is: its id, and the generation, snapshot and
    /// parent of the directory it last committed or read. See [`Identity`].
    pub fn identity(&self) -> Identity {
        let lineage = self.lineage.lock().unwrap();
        Identity {
            collection_id: self.collection_id,
            generation: lineage.generation,
            snapshot: lineage.snapshot,
            parent: lineage.parent,
        }
    }

    /// [`Collection::identity`], with the time and the journal sequence the
    /// directory `snapshot` names records. See [`IdentityRecord`].
    pub fn identity_record(&self) -> IdentityRecord {
        let lineage = self.lineage.lock().unwrap();
        IdentityRecord {
            identity: Identity {
                collection_id: self.collection_id,
                generation: lineage.generation,
                snapshot: lineage.snapshot,
                parent: lineage.parent,
            },
            saved_at: lineage.saved_at.clone(),
            sequence: lineage.sequence,
        }
    }

    /// Record `record` as the directory this collection last committed or
    /// read, which a save does once its directory is committed and a load
    /// does from the manifest it read. The id is the field's and is set
    /// apart from this.
    pub(crate) fn set_lineage(&self, record: &IdentityRecord) {
        debug_assert_eq!(record.identity.collection_id, self.collection_id);
        *self.lineage.lock().unwrap() = Lineage {
            generation: record.identity.generation,
            snapshot: record.identity.snapshot,
            parent: record.identity.parent,
            saved_at: record.saved_at.clone(),
            sequence: record.sequence,
        };
    }

    /// The sequence the checkpoint in the collection's directory holds.
    pub fn journal_sequence(&self) -> u64 {
        *self.journal_sequence.lock().unwrap()
    }

    /// Record the sequence a checkpoint holds, or the one a load read back
    /// from the manifest.
    pub(crate) fn set_journal_sequence(&self, sequence: u64) {
        *self.journal_sequence.lock().unwrap() = sequence;
    }

    /// The journal this collection hands its records to, as a caller sees
    /// it. `None` on a collection with no sink and on one whose sink is
    /// not a journal.
    ///
    /// The sink's guard is taken alone and released before the checkpoint
    /// sequence is read, so nothing is held across anything.
    pub fn journal_status(&self) -> Option<JournalStatus> {
        let (path, durability, sequence_reached, records, bytes, segments) = {
            let slot = self.sink.lock().unwrap();
            let sink = slot.attached.as_ref()?;
            let path = sink.journal_path()?.to_path_buf();
            let durability = sink.durability()?;
            (
                path,
                durability,
                sink.sequence_reached(),
                sink.committed_operations().unwrap_or(0),
                sink.journal_bytes(),
                sink.journal_segments().unwrap_or(0),
            )
        };
        Some(JournalStatus {
            path,
            durability,
            checkpoint_sequence: self.journal_sequence(),
            sequence_reached,
            records,
            bytes,
            segments,
        })
    }

    /// The interval policy's thread, where the sink runs one. Tests only.
    #[cfg(test)]
    pub(crate) fn flusher_watch(&self) -> Option<crate::flusher::Watch> {
        self.sink.lock().unwrap().attached.as_ref()?.flusher_watch()
    }

    /// Make every record handed over durable whatever the policy, and
    /// report the sequence the sink has reached, which is what a checkpoint
    /// records. `None` where no sink is attached.
    ///
    /// The mutation guard is the caller's, because a checkpoint syncs and
    /// then saves under one hold, so nothing is handed over between the two.
    ///
    /// A sync that fails does not stop the checkpoint, since the save writes
    /// the collection from memory and its commit makes every record durable
    /// whatever the journal holds. It is logged, and it leaves a fault where
    /// none stands, so a save that then fails leaves the collection refusing
    /// mutations, as a failed commit does. A child forked from the process
    /// that opened the journal is refused, since its save would race the
    /// parent's. `backup` says the sync is a backup's, whose commit leaves
    /// the fault, since a backup does not write the collection's own
    /// directory. A sync that succeeds clears no fault, and leaves a failed
    /// sync the interval policy's thread holds where it is.
    pub(crate) fn sync_sink_locked(&self, backup: bool) -> Result<Option<u64>, Error> {
        let mut slot = self.sink.lock().unwrap();
        let Some(sink) = slot.attached.as_mut() else {
            return Ok(None);
        };
        let synced = sink.sync();
        let reached = sink.sequence_reached();
        match synced {
            Ok(()) => {}
            Err(error @ Error::JournalForked { .. }) => return Err(error),
            Err(error) => {
                let message = error.to_string();
                if backup {
                    warn!(target: "zeusdb_vector_database::journal",
                        operation = "backup_sync_failed",
                        sequence = reached,
                        error = %message,
                        "The journal could not be synced before the backup; the backup writes the \
                         collection from memory and goes on, and the fault stands until a \
                         checkpoint commits"
                    );
                } else {
                    warn!(target: "zeusdb_vector_database::journal",
                        operation = "checkpoint_sync_failed",
                        sequence = reached,
                        error = %message,
                        "The journal could not be synced before the checkpoint; the checkpoint \
                         writes the collection from memory and goes on, and its commit clears the \
                         fault"
                    );
                }
                if slot.fault.is_none() {
                    slot.fault = Some(SinkFault {
                        sequence: reached,
                        error: message,
                        moved: None,
                    });
                }
            }
        }
        Ok(Some(reached))
    }

    /// Roll the sink onto the checkpoint `base`, whose directory has just
    /// committed and holds every record the sink holds, and clear the fault
    /// a failed commit left, since that directory holds the collection as
    /// this process has it. The sink's roll discards a failed sync the
    /// interval policy's thread holds, for the same reason. Does nothing
    /// where no sink is attached. The
    /// mutation guard is the caller's. A roll that fails leaves the fault,
    /// and the sink takes nothing more until a later checkpoint rolls it.
    pub(crate) fn roll_sink_locked(&self, base: SegmentBase) -> Result<(), Error> {
        let mut slot = self.sink.lock().unwrap();
        match slot.attached.as_mut() {
            Some(sink) => {
                sink.roll(base)?;
                slot.fault = None;
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// End the load that gave this collection, once the caller has given the
    /// warnings of its [`crate::Recovery`] and before it changes the
    /// collection. The load leaves the last segment of another save where it
    /// is if that holds no record, since nothing else on the disk shows that
    /// save, and this deletes it. A process that stops before that finds the
    /// segment at the next load, which gives the same warning. One that will
    /// not go is tried again by the next save of the caller's into the
    /// directory of its journal.
    pub fn end_load(&self) -> Result<(), Error> {
        let _writers = self.writers.lock().unwrap();
        self.end_load_locked()
    }

    /// [`Collection::end_load`], with the mutation guard already held.
    pub(crate) fn end_load_locked(&self) -> Result<(), Error> {
        match self.sink.lock().unwrap().attached.as_mut() {
            Some(sink) => sink.end_load(),
            None => Ok(()),
        }
    }

    /// The refusal a collection read only meets for a mutation, a checkpoint
    /// and a journal, where its sink takes nothing.
    pub(crate) fn sink_refusal(&self) -> Option<Error> {
        let slot = self.sink.lock().unwrap();
        Refusing::of(slot.attached.as_deref()?).map(|refusing| refusing.error())
    }

    /// Whether the collection is read only for features its directory
    /// holds, which refuses a save into any directory and a backup.
    pub(crate) fn sink_read_only_features(&self) -> bool {
        let slot = self.sink.lock().unwrap();
        slot.attached
            .as_ref()
            .is_some_and(|sink| sink.read_only_features().is_some())
    }

    /// The refusal of a collection read only for a value its directory
    /// holds past the bound on a vector's norm or on a sparse value, which
    /// refuses a save into any
    /// directory and a backup as well as every mutation and checkpoint, in
    /// the words of the sink's reason. `None` for every other collection.
    pub(crate) fn sink_bound_refusal(&self) -> Option<Error> {
        let slot = self.sink.lock().unwrap();
        let sink = slot.attached.as_deref()?;
        if !sink.read_only_bound() {
            return None;
        }
        Refusing::of(sink).map(|refusing| refusing.error())
    }

    /// The directory a collection read only was read from, where its sink
    /// takes nothing, whatever makes it read only.
    pub(crate) fn sink_read_only_directory(&self) -> Option<std::path::PathBuf> {
        let slot = self.sink.lock().unwrap();
        let (directory, _) = slot.attached.as_ref()?.read_only()?;
        Some(directory.to_path_buf())
    }

    /// The file name and the collection id the sink names, for the manifest
    /// a checkpoint writes. `None` where no sink is attached or where the
    /// sink is not a file.
    pub(crate) fn sink_journal_names(&self) -> Option<(String, u128)> {
        let slot = self.sink.lock().unwrap();
        let sink = slot.attached.as_ref()?;
        let file = sink.journal_file()?.to_string();
        let id = sink.journal_collection_id()?;
        Some((file, id))
    }

    /// The path the sink's file sits at, where it has one.
    pub(crate) fn sink_journal_path(&self) -> Option<std::path::PathBuf> {
        let slot = self.sink.lock().unwrap();
        slot.attached
            .as_ref()?
            .journal_path()
            .map(|p| p.to_path_buf())
    }

    /// Detach the sink, returning it, so that nothing is recorded from now
    /// on. The fault it left goes with it, since the fault is about its
    /// records. Under `writers`, as [`Collection::attach_sink`] is.
    pub fn detach_sink(&self) -> Option<Box<dyn OperationSink>> {
        let _writers = self.writers.lock().unwrap();
        self.detach_sink_locked()
    }

    /// [`Collection::detach_sink`] with `writers` already held, for a caller
    /// that undoes a sink it attached under the same hold.
    pub(crate) fn detach_sink_locked(&self) -> Option<Box<dyn OperationSink>> {
        let mut slot = self.sink.lock().unwrap();
        slot.fault = None;
        slot.attached.take()
    }

    /// Whether a sink is attached. `apply`, `apply_legacy`, `apply_withdrawn`
    /// and `journal_to` ask it under `writers`.
    fn sink_attached(&self) -> bool {
        self.sink.lock().unwrap().attached.is_some()
    }

    /// Whether a sink is attached, and, where it takes nothing, what its
    /// refusal names, under one hold of the sink's guard. The insert path
    /// asks once per batch, under `writers`.
    fn sink_state(&self) -> (bool, Option<Refusing>) {
        let slot = self.sink.lock().unwrap();
        match slot.attached.as_deref() {
            None => (false, None),
            Some(sink) => (true, Refusing::of(sink)),
        }
    }

    /// Hand one operation's record to the sink, where one is attached,
    /// building the operation only then. For the kinds whose record is a
    /// few bytes; the insert path encodes its own record ahead of the id
    /// and hands the bytes to [`Collection::append_record`]. Refused with
    /// the fault while one stands.
    fn record(&self, operation: impl FnOnce() -> Operation) -> Result<(), Error> {
        let mut slot = self.sink.lock().unwrap();
        slot.refuse_if_faulted()?;
        let Some(sink) = slot.attached.as_mut() else {
            return Ok(());
        };
        let operation = operation();
        let mut payload = Vec::new();
        operation.encode(&mut payload);
        sink.append(operation.kind(), &payload)
    }

    /// [`Collection::record`] for a record of `kind` the caller encodes
    /// from borrowed parts, so nothing is cloned to build an operation. The
    /// bytes are encoded only where a sink is attached.
    fn record_encoded(
        &self,
        kind: OperationKind,
        encode: impl FnOnce(&mut Vec<u8>),
    ) -> Result<(), Error> {
        let mut slot = self.sink.lock().unwrap();
        slot.refuse_if_faulted()?;
        let Some(sink) = slot.attached.as_mut() else {
            return Ok(());
        };
        let mut payload = Vec::new();
        encode(&mut payload);
        sink.append(kind, &payload)
    }

    /// Hand one record's bytes, already encoded, to the sink, where one is
    /// attached. Refused with the fault while one stands.
    fn append_record(&self, kind: OperationKind, payload: &[u8]) -> Result<(), Error> {
        let mut slot = self.sink.lock().unwrap();
        slot.refuse_if_faulted()?;
        match slot.attached.as_mut() {
            Some(sink) => sink.append(kind, payload),
            None => Ok(()),
        }
    }

    /// Commit what the sink holds, where one is attached, after the last
    /// record of a call and before the call mutates.
    ///
    /// A commit that fails is a failure the seam holds on to. The
    /// caller refuses every record the commit was to make durable, and the
    /// sink has withdrawn them where it could. The failure is written onto
    /// the slot with the sequence the sink had reached, and every record
    /// after it is refused with it until a checkpoint commits; see
    /// [`SinkSlot`].
    fn commit_records(&self) -> Result<(), Error> {
        let mut slot = self.sink.lock().unwrap();
        let Some(sink) = slot.attached.as_mut() else {
            return Ok(());
        };
        match sink.commit() {
            Ok(()) => Ok(()),
            Err(error) => {
                let sequence = sink.sequence_reached();
                let message = error.to_string();
                tracing::error!(target: "zeusdb_vector_database::journal",
                    operation = "journal_commit_failed",
                    sequence = sequence,
                    error = %message,
                    "The journal's commit failed; its records are refused and withdrawn where \
                     the journal allowed, and nothing is recorded until a checkpoint commits"
                );
                slot.fault = Some(SinkFault {
                    sequence,
                    error: message,
                    moved: None,
                });
                Err(error)
            }
        }
    }

    /// The refusal a child forked from the process that opened the sink
    /// meets, where this is such a child; see [`OperationSink::forked`].
    fn sink_forked(&self) -> Option<Error> {
        self.sink
            .lock()
            .unwrap()
            .attached
            .as_deref()
            .and_then(|sink| sink.forked())
    }

    /// The fault a failed commit left, where it stands, which a batch reads
    /// at the start of each segment.
    fn sink_fault(&self) -> Option<SinkFault> {
        self.sink.lock().unwrap().fault.clone()
    }

    /// Withdraw what the sink holds since the last commit, after `error`
    /// failed an append once a call's admission was over, and leave the
    /// fault, as a failed commit leaves it. Returns `error` with what the
    /// withdrawal achieved said after it.
    ///
    /// The ids and the levels admission issued for the call stay issued
    /// while a replay of the withdrawn records may not consume them, so the
    /// collection takes nothing more until a checkpoint writes it from
    /// memory. A refusal the sink gives before it writes anything is
    /// returned as it is: the fault's own, a forked child's, and a sink that
    /// takes no record. Each is told apart by asking the slot and the sink
    /// what the append asked them before it wrote, and not by the error's
    /// variant, since a sink that takes no record refuses in several.
    fn withdraw_records(&self, error: Error) -> Error {
        let mut slot = self.sink.lock().unwrap();
        if slot.refuse_if_faulted().is_err() {
            return error;
        }
        let Some(sink) = slot.attached.as_mut() else {
            return error;
        };
        if sink.read_only().is_some() {
            return error;
        }
        let error = sink.withdraw().attach_to(error);
        let sequence = sink.sequence_reached();
        let message = error.to_string();
        tracing::error!(target: "zeusdb_vector_database::journal",
            operation = "journal_append_failed",
            sequence = sequence,
            error = %message,
            "An append failed once the call's admission was over; the call's records are \
             refused and withdrawn where the journal allowed, and nothing is recorded until a \
             checkpoint commits"
        );
        slot.fault = Some(SinkFault {
            sequence,
            error: message,
            moved: None,
        });
        error
    }

    /// Leave the fault on the sink after `error`, a failure that no valid
    /// record reaches once its record has committed, so the collection
    /// takes nothing more until a checkpoint writes it from memory. Does
    /// nothing where no sink is attached.
    fn fault_sink(&self, error: &str) {
        let mut slot = self.sink.lock().unwrap();
        let Some(sink) = slot.attached.as_ref() else {
            return;
        };
        let sequence = sink.sequence_reached();
        tracing::error!(target: "zeusdb_vector_database::journal",
            operation = "journal_install_failed",
            sequence = sequence,
            error = %error,
            "A committed record could not be installed; nothing is recorded until a checkpoint \
             commits"
        );
        slot.fault = Some(SinkFault {
            sequence,
            error: error.to_string(),
            moved: None,
        });
    }

    /// Leave the fault of a checkpoint that moved its directory `target`
    /// into place and could not sync the folder it sits in, where `error`
    /// is the sync's. A record taken under the checkpoint the journal still
    /// follows would not replay over the directory now in place, so nothing
    /// is recorded until a checkpoint commits. The fault replaces one that
    /// stands, since this refusal is the one the next checkpoint clears.
    /// Does nothing where no sink is attached.
    pub(crate) fn fault_after_move(&self, target: &str, error: &str) {
        let mut slot = self.sink.lock().unwrap();
        let Some(sink) = slot.attached.as_ref() else {
            return;
        };
        let sequence = sink.sequence_reached();
        tracing::error!(target: "zeusdb_vector_database::journal",
            operation = "checkpoint_not_durable",
            sequence = sequence,
            directory = target,
            error = %error,
            "A checkpoint moved its directory into place and the folder it sits in could not be \
             synced; nothing is recorded until a checkpoint commits"
        );
        slot.fault = Some(SinkFault {
            sequence,
            error: error.to_string(),
            moved: Some(target.to_string()),
        });
    }

    /// Distinct terms the sparse space's dictionary holds, where it has
    /// one.
    pub fn term_count(&self) -> Option<usize> {
        let layer = self.sparse()?.text.as_ref()?;
        Some(layer.dictionary.read().unwrap().len())
    }

    /// Every space's name and declaration, in declaration order.
    pub fn space_configs(&self) -> Vec<(SpaceName, SpaceConfig)> {
        self.spaces
            .iter()
            .map(|named| {
                let config = match &named.space {
                    Space::Dense(dense) => SpaceConfig::Dense(dense.config()),
                    Space::Sparse(sparse) => sparse.space_config(),
                };
                (named.name.clone(), config)
            })
            .collect()
    }

    /// The vector width.
    pub fn dim(&self) -> usize {
        self.dense().dim
    }

    /// The distance space, normalised: cosine, l2, l1 or dot.
    pub fn metric(&self) -> &str {
        &self.dense().metric
    }

    /// The graph degree. See `DenseSpace::m`.
    pub fn m(&self) -> usize {
        self.dense().m()
    }

    /// The construction width. See `DenseSpace::ef_construction`.
    pub fn ef_construction(&self) -> usize {
        self.dense().ef_construction()
    }

    /// The record count declared at creation. The one read of it, for the
    /// reason `DenseSpace::m` gives.
    pub fn expected_size(&self) -> usize {
        self.expected_size.load(Ordering::Acquire)
    }

    /// The counter `add` maintains, which `get_stats` reports as
    /// `total_vectors`.
    pub fn vector_count(&self) -> usize {
        *self.vector_count.lock().unwrap()
    }

    /// Whether the space was declared with quantization.
    pub fn has_quantization(&self) -> bool {
        self.dense().has_quantization()
    }

    /// Whether the quantizer is fitted, the codebook or the scales.
    pub fn can_use_quantization(&self) -> bool {
        self.dense().can_use_quantization()
    }

    /// Whether the graph scores against codes. Takes the graph's read guard.
    pub fn is_quantized(&self) -> bool {
        self.dense().is_quantized()
    }

    /// The storage mode as `get_storage_mode` reports it.
    ///
    /// Reads each value only where the name depends on it. The declaration
    /// comes first, the quantizer is asked only on a space that declares one,
    /// and the graph only once the quantizer is fitted, so a space without
    /// quantization reads neither. `try_storage_mode` gives the same names
    /// through `storage_mode_name`.
    ///
    /// Reaches the graph's read guard through `is_quantized` where the
    /// quantizer is fitted, so it cannot be asked under a storage guard;
    /// `remove_point_internal` reads it before it takes any.
    pub fn storage_mode(&self) -> String {
        if !self.has_quantization() {
            "raw_only".to_string()
        } else if !self.can_use_quantization() {
            if self.training_threshold_reached.load(Ordering::Acquire) {
                "raw_ready_for_training".to_string()
            } else {
                "raw_collecting_for_training".to_string()
            }
        } else if self.is_quantized() {
            "quantized_active".to_string()
        } else {
            "raw_trained_not_rebuilt".to_string()
        }
    }

    /// The storage mode's name, from whether the quantizer is fitted and
    /// whether the graph scores against codes.
    fn storage_mode_name(&self, fitted: bool, active: bool) -> &'static str {
        if !self.has_quantization() {
            "raw_only"
        } else if !fitted {
            if self.training_threshold_reached.load(Ordering::Acquire) {
                "raw_ready_for_training"
            } else {
                "raw_collecting_for_training"
            }
        } else if active {
            "quantized_active"
        } else {
            "raw_trained_not_rebuilt"
        }
    }

    /// The number of live records, which is `len(index)`.
    ///
    /// Reads the id store, which is the record set: every insertion path
    /// writes it, removal keys on it, and `contains`, `list` and `count` all
    /// read the same store, so none of them can disagree with this.
    pub fn len(&self) -> usize {
        self.ids.read().unwrap().len()
    }

    /// Whether the index holds no live record.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether a record with this id is in the index
    ///
    /// Reads the id store, which is the record set. Every insertion path
    /// writes it, `remove_point_internal` keys its removal on it,
    /// `add(overwrite=True)` keys its collision test on it, and `compact`
    /// rebuilds the graph from it.
    pub fn contains(&self, id: &str) -> bool {
        self.ids.read().unwrap().contains_name(id)
    }

    // ------------------------------------------------------------------
    // The reads a caller holding the interpreter makes without waiting.
    // Each is the accessor of its name without the `try_` prefix, taking
    // every guard it takes without waiting, and gives `None` where a writer
    // holds one of them, a thread waits for one or a panic poisoned one. The
    // binding asks one of these with the interpreter held, and asks the
    // waiting accessor with the interpreter released only where it gives
    // `None`, so a cheap call pays no hand-off of the interpreter and never
    // waits with it held.
    // ------------------------------------------------------------------

    /// [`Collection::len`] without waiting.
    pub fn try_len(&self) -> Option<usize> {
        Some(self.ids.try_read()?.len())
    }

    /// [`Collection::contains`] without waiting.
    pub fn try_contains(&self, id: &str) -> Option<bool> {
        Some(self.ids.try_read()?.contains_name(id))
    }

    /// [`Collection::vector_count`] without waiting.
    pub fn try_vector_count(&self) -> Option<usize> {
        Some(*self.vector_count.try_lock()?)
    }

    /// [`Collection::can_use_quantization`] without waiting.
    pub fn try_can_use_quantization(&self) -> Option<bool> {
        self.dense().try_can_use_quantization()
    }

    /// [`Collection::is_quantized`] without waiting.
    pub fn try_is_quantized(&self) -> Option<bool> {
        self.dense().try_is_quantized()
    }

    /// [`Collection::storage_mode`] without waiting.
    pub fn try_storage_mode(&self) -> Option<String> {
        let fitted = self.dense().try_can_use_quantization()?;
        let active = self.dense().try_is_quantized()?;
        Some(self.storage_mode_name(fitted, active).to_string())
    }

    /// [`Collection::indexed_fields`] without waiting.
    pub fn try_indexed_fields(&self) -> Option<Vec<String>> {
        Some(self.columns.try_read()?.declared().to_vec())
    }

    /// [`Collection::metadata`] without waiting.
    pub fn try_metadata(&self, key: &str) -> Option<Option<String>> {
        Some(self.metadata.try_lock()?.get(key).cloned())
    }

    /// [`Collection::all_metadata`] without waiting.
    pub fn try_all_metadata(&self) -> Option<BTreeMap<String, String>> {
        let meta_lock = self.metadata.try_lock()?;
        Some(
            meta_lock
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        )
    }

    /// The `path` [`Collection::journal_status`] reports, read under the
    /// sink's guard alone and without waiting.
    pub fn try_journal_path(&self) -> Option<Option<std::path::PathBuf>> {
        let slot = self.sink.try_lock()?;
        Some(slot.attached.as_ref().and_then(|sink| {
            sink.durability()?;
            sink.journal_path().map(std::path::Path::to_path_buf)
        }))
    }

    /// [`Collection::identity_record`] without waiting.
    pub fn try_identity_record(&self) -> Option<IdentityRecord> {
        let lineage = self.lineage.try_lock()?;
        Some(IdentityRecord {
            identity: Identity {
                collection_id: self.collection_id,
                generation: lineage.generation,
                snapshot: lineage.snapshot,
                parent: lineage.parent,
            },
            saved_at: lineage.saved_at.clone(),
            sequence: lineage.sequence,
        })
    }

    /// Whether the sparse space has a text layer, read without a guard,
    /// since the layer is declared at creation and never changes.
    pub fn takes_text(&self) -> bool {
        self.sparse().is_some_and(|space| space.text.is_some())
    }

    /// A record's sparse vector held to the rules the insert holds it to
    /// that the collection's declaration settles, being a sparse space
    /// declared, the vector's own rules and its weighting's, read without a
    /// guard, since the declaration never changes. The binding applies it
    /// to a record's vector before the record takes a generated id, so a
    /// record it refuses takes none.
    pub fn screen_sparse_record(&self, vector: SparseRef<'_>) -> Result<(), Error> {
        self.sparse()
            .ok_or(Error::NoSparseSpace)?
            .config()
            .weighting
            .validate_bounded_record(vector)
    }

    /// Live records matching a filter, or every live record when none is given.
    ///
    /// **Exact.** Where every field the filter names is declared, this counts
    /// the bits of the columns' selection. Where some are, it judges the
    /// metadata of the records the declared fields leave, or of every record
    /// where they leave more than a third, and where none are, the metadata
    /// of every record. It cannot stop early:
    /// a count is a statement about the whole index, so the first record it
    /// skipped would make the answer a lower bound rather than a count.
    /// `admit_plan` stops at `FULL_SCAN_THRESHOLD` because a search only
    /// needs to know whether the matching set is small enough to rank directly,
    /// which is a question an early exit answers and this one is not.
    ///
    /// The filter arrives compiled, so nothing here can fail on it and there is
    /// no error channel, which is the argument `MetadataAdmit::judge` makes for
    /// the search path. A filter matching every record is one map length, as is
    /// no filter at all.
    pub fn count(&self, filter: Option<&Filter>) -> usize {
        let Some(conditions) = filter else {
            return self.ids.read().unwrap().len();
        };
        if conditions.matches_every_record() {
            return self.ids.read().unwrap().len();
        }

        // The columns answer this outright where every field is declared,
        // as a population count over the bitmap rather than a walk. Where
        // one field has no column the declared ones bound the candidates
        // and the metadata decides among them, which is the same count over
        // fewer reads. The bound holds positions, and a close-up moves the
        // records to other positions, so the bound is read in the metadata
        // under the hold it was selected under: the metadata's guard first
        // and the columns' second, which is the declared order and the
        // order a search takes them in, both held from the selection to the
        // end of the walk. A removed record holds no entry, which is the
        // liveness check. The two other arms read no position under the
        // columns' guard, so the exact count lets both guards go and the
        // walk over every record holds the metadata's alone.
        let vector_metadata = self.vector_metadata.read().unwrap();
        let columns = self.columns.read().unwrap();
        let selection = columns.select(conditions);
        #[cfg(test)]
        COUNT_HOOK.with(|hook| {
            if let Some(hook) = hook.borrow_mut().as_mut() {
                hook();
            }
        });
        match selection {
            Selection::Exact(selected) => {
                drop(columns);
                drop(vector_metadata);
                selected.count()
            }
            Selection::Narrowed(bound, _) => {
                let mut counted = 0;
                bound.for_each(|slot| {
                    if vector_metadata
                        .get(slot)
                        .is_some_and(|fields| matches_filter(&fields, conditions))
                    {
                        counted += 1;
                    }
                });
                counted
            }
            Selection::Whole(_) => {
                drop(columns);
                vector_metadata
                    .iter()
                    .filter(|(_, fields)| matches_filter(fields, conditions))
                    .count()
            }
        }
    }

    /// The metadata fields this index built a column for, in the order they
    /// were declared. Empty on an index created without `indexed_fields`.
    pub fn indexed_fields(&self) -> Vec<String> {
        self.columns.read().unwrap().declared().to_vec()
    }

    /// Records by id, with the vector where one was asked for.
    ///
    /// Looks the ids up in the id store. An absent id is dropped, or reported
    /// through `Error::RecordsAbsent`, which counts the absent ids and names
    /// the first ten in sorted order, when `strict` is set. The vector is the
    /// raw one where the index holds one
    /// and the reconstruction from the codes where it does not, which under
    /// `quantized_only` is every record once training completes. The contract
    /// behind those choices is documented on the Python entry point.
    pub fn records(
        &self,
        ids: Vec<String>,
        return_vector: bool,
        strict: bool,
    ) -> Result<Vec<RecordView>, Error> {
        trace!(
            target: LOG_TARGET,
            operation = "get_records",
            record_count = ids.len(),
            return_vector = return_vector,
            "Retrieving records"
        );

        let mut records = Vec::with_capacity(ids.len());
        let mut absent: Vec<String> = Vec::new();

        // Use read locks for concurrent access. The id store is the record
        // set, and the graph is where the raw vectors live, so both are taken
        // here and in that order.
        let store = self.ids.read().unwrap();
        let index = self.dense().index.read().unwrap();
        let pq_codes = self.dense().pq_codes.read().unwrap();
        let vector_metadata = self.vector_metadata.read().unwrap();
        let raws = index.raw_vectors();

        for id in ids {
            // The position, and whether the record exists in either storage
            let slot = store.slot_of(&id);
            let exists = slot.is_some() || pq_codes.contains_key(&id);

            if exists {
                let metadata = slot
                    .and_then(|slot| vector_metadata.get(slot))
                    .map(|fields| fields.to_map())
                    .unwrap_or_default();

                let vector = if return_vector {
                    // Priority: raw vector > PQ reconstruction
                    if let Some(raw_vector) = slot.and_then(|slot| raws.get(slot)) {
                        // Case 1: Raw vector available (QuantizedWithRaw mode or non-quantized)
                        Some(raw_vector.to_vec())
                    } else if let (Some(pq), Some(codes)) = (&self.dense().pq, pq_codes.get(&id)) {
                        // Case 2: Only quantized codes available (QuantizedOnly mode)
                        match pq.reconstruct(codes) {
                            Ok(reconstructed) => Some(reconstructed),
                            Err(e) => {
                                warn!(target: LOG_TARGET, operation = "vector_reconstruction", vector_id = %id, error = %e, "Failed to reconstruct vector");
                                None
                            }
                        }
                    } else {
                        // Case 3: a scalar row, decoded through the scales,
                        // and nothing where the record holds no vector data
                        slot.and_then(|slot| index.int8_reconstruct(slot))
                    }
                } else {
                    None
                };

                records.push(RecordView {
                    id,
                    metadata,
                    vector,
                });
            } else if strict {
                absent.push(id);
            }
        }

        if !absent.is_empty() {
            // Every absent id rather than the first, because a caller correcting
            // a list wants the whole list. Sorted so the message does not depend
            // on the order the ids were asked in.
            absent.sort();
            return Err(Error::RecordsAbsent { absent });
        }

        trace!(
            target: LOG_TARGET,
            operation = "get_records_complete",
            found_records = records.len(),
            "Records retrieval completed"
        );
        Ok(records)
    }

    /// One page of records, as (id, metadata), in ascending internal id,
    /// which is arrival order.
    ///
    /// `after` names the last record the caller saw and the page is every
    /// record above it, which holds still under deletion where `offset` does
    /// not. The two are not combined: both given raises, and a cursor the index
    /// no longer holds raises rather than paging from somewhere else. The
    /// reasoning is documented on the Python entry point.
    pub fn list(
        &self,
        number: usize,
        offset: usize,
        after: Option<&str>,
    ) -> Result<Listing, Error> {
        let ids = self.ids.read().unwrap();
        let vector_metadata = self.vector_metadata.read().unwrap();

        let cursor = match after {
            None => None,
            Some(id) => {
                if offset != 0 {
                    return Err(Error::ListAfterWithOffset {
                        after: id.to_string(),
                        offset,
                    });
                }
                let Some(internal) = ids.slot_of(id) else {
                    return Err(Error::ListCursorMissing {
                        after: id.to_string(),
                    });
                };
                Some(internal)
            }
        };

        // The store walks in increasing internal id order, which is the
        // order the page is in, so the page is a window on that walk.
        let mut results = Vec::with_capacity(number.min(ids.len()));
        for (internal, id) in ids
            .iter()
            .filter(|&(internal, _)| cursor.is_none_or(|from| internal > from))
            .skip(offset)
            .take(number)
        {
            let metadata = vector_metadata
                .get(internal)
                .map(|fields| fields.to_map())
                .unwrap_or_default();
            results.push((id.to_string(), metadata));
        }
        Ok(results)
    }

    /// Add index-level metadata, merging the pairs into what is held.
    ///
    /// Under the mutation guard, taken first as every other durable mutation
    /// takes it, so a save, which holds the guard for its four phases, and
    /// every other mutation are ordered against this one. The metadata mutex
    /// alone keeps the map whole and does not order this call against the
    /// mutations a save records. The pairs are what `config.json` writes
    /// under `metadata`. The binding calls this with the interpreter lock
    /// released, since waiting for another writer with it held would stall
    /// every Python thread for the length of that writer.
    ///
    /// The pairs are handed to the sink, in key order, before they are
    /// merged, and a sink that refuses them refuses the call.
    pub fn add_metadata(&self, metadata: HashMap<String, String>) -> Result<(), Error> {
        let _writers = self.writers.lock().unwrap();
        self.record(|| {
            let mut pairs: Vec<(String, String)> = metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            pairs.sort();
            Operation::AddMetadata { pairs }
        })?;
        self.commit_records()?;
        self.add_metadata_locked(metadata);
        Ok(())
    }

    /// The body of `add_metadata`, with the mutation guard held by the
    /// caller and the record already handed over.
    pub(super) fn add_metadata_locked(&self, metadata: HashMap<String, String>) {
        let mut meta_lock = self.metadata.lock().unwrap();
        for (key, value) in metadata {
            meta_lock.insert(key, value);
        }
    }

    /// Get index-level metadata value
    pub fn metadata(&self, key: &str) -> Option<String> {
        let meta_lock = self.metadata.lock().unwrap();
        meta_lock.get(key).cloned()
    }

    /// Get all index-level metadata, the keys in code point order
    pub fn all_metadata(&self) -> BTreeMap<String, String> {
        let meta_lock = self.metadata.lock().unwrap();
        meta_lock
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    /// Generate a unique ID for a vector
    ///
    /// From a counter of its own rather than from the internal id counter. See
    /// `generated_ids` for what each of the two has to guarantee and why one
    /// counter could not do both.
    pub fn generate_id(&self) -> String {
        let mut counter = self.generated_ids.lock().unwrap();
        *counter += 1;
        format!("vec_{}", *counter)
    }

    /// Raise the counter behind generated ids to the N of `id` where `id`
    /// is `vec_N` and N is one [`generated_number`] counts, so the next
    /// generated id follows every id a record of the collection has held.
    ///
    /// Called by every install, the live one and a replayed one, and by a
    /// withdrawn insert, whose id the live collection issued before its
    /// commit failed. A load raises the counter the same way over the ids
    /// its checkpoint holds, so the rule is one rule on every path.
    pub(crate) fn follow_generated_id(&self, id: &str) {
        if let Some(held) = generated_number(id) {
            let mut counter = self.generated_ids.lock().unwrap();
            *counter = (*counter).max(held);
        }
    }
}

/// The largest N the counter behind generated ids follows, being half of
/// `usize`'s range, so a counter raised to it still issues that many ids
/// before it could wrap. An id `vec_N` above it is one the counter reaches
/// only after that many ids.
pub(crate) const GENERATED_ID_CEILING: usize = usize::MAX >> 1;

/// The N of an id of the form `vec_N`, where N parses as a `usize` at or
/// below [`GENERATED_ID_CEILING`], and `None` for every other id.
pub(crate) fn generated_number(id: &str) -> Option<usize> {
    id.strip_prefix("vec_")
        .and_then(|rest| rest.parse::<usize>().ok())
        .filter(|&n| n <= GENERATED_ID_CEILING)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::disallowed_types)]

    use super::construct::MAX_DIM;
    use super::journal_support::TempDir;
    use super::{
        Collection, Declaration, Int8Codec, Int8Scale, ParsedRecord, SparseHalf, StorageMode,
    };
    use crate::journal::Durability;
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Arc;
    use zeusdb_vector_core::test_support::clustered;
    use zeusdb_vector_core::{SparseVector, JOURNAL_MAX_PAYLOAD};
    use zeusdb_vector_sparse::SparseConfig;

    /// The journal's payload ceiling is derived from this crate's ceilings,
    /// being a codebook at the widest `dim` and the most centroids `bits`
    /// admits, plus a mebibyte, so a change to either ceiling here is a
    /// change to the journal's bound as well.
    #[test]
    fn the_journal_payload_ceiling_follows_the_declaration_ceilings() {
        let most_centroids = 1usize << 8;
        assert_eq!(
            JOURNAL_MAX_PAYLOAD,
            MAX_DIM * most_centroids * 4 + (1 << 20)
        );
    }

    /// `hold` takes a guard on a thread of its own and holds it, sending on
    /// its first channel once it holds it and letting it go once the second
    /// receives, and `check` runs on this thread while it is held.
    fn while_held(hold: impl FnOnce(Sender<()>, Receiver<()>) + Send, check: impl FnOnce()) {
        std::thread::scope(|scope| {
            let (held_tx, held_rx) = channel();
            let (done_tx, done_rx) = channel();
            scope.spawn(move || hold(held_tx, done_rx));
            held_rx.recv().unwrap();
            check();
            done_tx.send(()).unwrap();
        });
    }

    /// A collection of `n` records of width two, each with the field `cat`
    /// declared and filled, quantized by a codebook that fits at 1,000.
    fn quantized(n: usize) -> Collection {
        let declaration =
            Declaration::validate(2, "l2", 4, 50, 2000, vec!["cat".to_string()]).unwrap();
        let quantization = declaration
            .quantization(1, 2, 1000, None, StorageMode::QuantizedWithRaw)
            .unwrap();
        let collection = Collection::build(declaration, Some(quantization));
        let records: Vec<ParsedRecord> = (0..n)
            .map(|i| {
                let metadata: HashMap<String, Value> =
                    HashMap::from([("cat".to_string(), json!(i % 3))]);
                let x = (i % 97) as f32 / 97.0;
                let y = (i % 89) as f32 / 89.0;
                ParsedRecord::from((format!("r{i}"), vec![x, y], metadata))
            })
            .collect();
        let added = collection.add_records(records, vec![], false);
        assert_eq!(added.total_errors, 0, "{:?}", added.errors);
        collection
            .add_metadata(HashMap::from([("owner".to_string(), "test".to_string())]))
            .unwrap();
        collection
    }

    /// Each read a caller holding the interpreter makes without waiting
    /// gives what the waiting read gives where every guard it takes is free,
    /// and `None` while another thread holds one of them, or once a panic
    /// has poisoned one.
    #[test]
    fn every_read_without_waiting_gives_none_while_its_guard_is_held() {
        let dir = TempDir::new("try-reads");
        let trained = quantized(1000);
        trained
            .journal_to(
                dir.at("trained.zdb").to_str().unwrap(),
                Durability::default(),
            )
            .unwrap();
        let collecting = quantized(10);
        assert!(trained.is_quantized() && !collecting.can_use_quantization());

        for collection in [&trained, &collecting] {
            assert_eq!(collection.try_len(), Some(collection.len()));
            assert_eq!(collection.try_contains("r1"), Some(true));
            assert_eq!(collection.try_contains("absent"), Some(false));
            assert_eq!(
                collection.try_vector_count(),
                Some(collection.vector_count())
            );
            assert_eq!(
                collection.try_can_use_quantization(),
                Some(collection.can_use_quantization())
            );
            assert_eq!(
                collection.try_is_quantized(),
                Some(collection.is_quantized())
            );
            assert_eq!(
                collection.try_storage_mode(),
                Some(collection.storage_mode())
            );
            assert_eq!(
                collection.try_indexed_fields(),
                Some(collection.indexed_fields())
            );
            assert_eq!(
                collection.try_metadata("owner"),
                Some(collection.metadata("owner"))
            );
            assert_eq!(
                collection.try_all_metadata(),
                Some(collection.all_metadata())
            );
            assert_eq!(
                collection.try_journal_path(),
                Some(collection.journal_status().map(|status| status.path))
            );
            assert_eq!(
                collection.try_identity_record(),
                Some(collection.identity_record())
            );
            assert_eq!(collection.try_info(), Some(collection.info()));
            assert_eq!(
                collection.try_quantization_report(),
                Some(collection.quantization_report())
            );
            assert_eq!(
                collection.try_training_progress(),
                Some(collection.training_progress())
            );
            assert_eq!(
                collection.try_training_vectors_needed(),
                Some(collection.training_vectors_needed())
            );
        }

        let held = |held: Sender<()>, done: Receiver<()>| {
            held.send(()).unwrap();
            done.recv().unwrap();
        };
        let trained = &trained;
        let collecting = &collecting;
        while_held(
            |tx, rx| {
                let _ids = trained.ids.write().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_len(), None);
                assert_eq!(trained.try_contains("r1"), None);
                assert_eq!(trained.try_info(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _index = trained.dense().index.write().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_is_quantized(), None);
                assert_eq!(trained.try_storage_mode(), None);
                assert_eq!(trained.try_info(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _trained = trained
                    .dense()
                    .pq
                    .as_ref()
                    .unwrap()
                    .is_trained
                    .write()
                    .unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_can_use_quantization(), None);
                assert_eq!(trained.try_quantization_report(), None);
                assert_eq!(trained.try_training_progress(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _count = trained.vector_count.lock().unwrap();
                held(tx, rx);
            },
            || assert_eq!(trained.try_vector_count(), None),
        );
        while_held(
            |tx, rx| {
                let _columns = trained.columns.write().unwrap();
                held(tx, rx);
            },
            || assert_eq!(trained.try_indexed_fields(), None),
        );
        while_held(
            |tx, rx| {
                let _metadata = trained.metadata.lock().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_metadata("owner"), None);
                assert_eq!(trained.try_all_metadata(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _sink = trained.sink.lock().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_journal_path(), None);
                assert_eq!(trained.try_info(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _lineage = trained.lineage.lock().unwrap();
                held(tx, rx);
            },
            || assert_eq!(trained.try_identity_record(), None),
        );
        while_held(
            |tx, rx| {
                let _training = collecting.training_ids.write().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(collecting.try_training_progress(), None);
                assert_eq!(collecting.try_training_vectors_needed(), None);
            },
        );
        while_held(
            |tx, rx| {
                let _training = trained.training_ids.write().unwrap();
                held(tx, rx);
            },
            || {
                assert_eq!(trained.try_training_progress(), None);
                assert_eq!(trained.try_training_vectors_needed(), None);
            },
        );

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ids = collecting.ids.write().unwrap();
            panic!("a panic under the id store's guard");
        }));
        assert!(poisoned.is_err());
        assert_eq!(collecting.try_len(), None);
        assert_eq!(collecting.try_contains("r1"), None);
    }

    /// `storage_mode` names each state of each kind of space, and
    /// `try_storage_mode` gives the same name where no guard is held.
    ///
    /// A space without quantization is `raw_only`, empty or filled, with or
    /// without a sparse space. A quantized space is
    /// `raw_collecting_for_training` below its training size,
    /// `raw_ready_for_training` once the threshold is reached with no
    /// quantizer fitted, `raw_trained_not_rebuilt` once the quantizer is
    /// fitted while the graph still scores raw vectors, and
    /// `quantized_active` once the training's rebuild has run. The ready
    /// state is set through the loader's setter, which a load of a directory
    /// saved in that state calls. The state between the fit and the rebuild
    /// is reached by fitting the space's own quantizer, or installing its
    /// codec, without the rebuild, which is what a failed rebuild leaves.
    #[test]
    fn storage_mode_names_each_state_of_each_kind_of_space() {
        const DIM: usize = 8;
        const TRAINING_SIZE: usize = 1000;
        let vectors = clustered(TRAINING_SIZE, DIM, 0x7a4f_341e);
        let records = |n: usize, sparse: bool| -> Vec<ParsedRecord> {
            vectors[..n]
                .iter()
                .enumerate()
                .map(|(i, vector)| ParsedRecord {
                    id: format!("r{i}"),
                    vector: vector.clone(),
                    sparse: sparse.then(|| {
                        SparseHalf::Vector(SparseVector {
                            dims: vec![(i % 7) as u32, 7 + (i % 5) as u32],
                            values: vec![1.0, 2.0],
                        })
                    }),
                    metadata: HashMap::new(),
                })
                .collect()
        };
        let fill = |collection: &Collection, n: usize, sparse: bool| {
            let added = collection.add_records(records(n, sparse), vec![], false);
            assert_eq!(added.total_errors, 0, "{:?}", added.errors);
        };
        let names = |collection: &Collection, expected: &str, state: &str| {
            assert_eq!(collection.storage_mode(), expected, "storage_mode, {state}");
            assert_eq!(
                collection.try_storage_mode().as_deref(),
                Some(expected),
                "try_storage_mode, {state}"
            );
        };
        let declaration = || Declaration::validate(DIM, "l2", 6, 60, 2000, Vec::new()).unwrap();

        let raw = Collection::build(declaration(), None);
        names(&raw, "raw_only", "no quantization, empty");
        fill(&raw, 200, false);
        names(&raw, "raw_only", "no quantization, filled");

        let with_sparse = Collection::build(
            declaration()
                .with_sparse("terms", SparseConfig::default())
                .unwrap(),
            None,
        );
        names(
            &with_sparse,
            "raw_only",
            "no quantization, a sparse space, empty",
        );
        fill(&with_sparse, 200, true);
        names(
            &with_sparse,
            "raw_only",
            "no quantization, a sparse space, filled",
        );

        type Fit = fn(&Collection, &[Vec<f32>]);
        let fit_codebook: Fit = |collection, sample| {
            let pq = collection.dense().pq.as_ref().unwrap();
            pq.train(sample).unwrap();
        };
        let fit_scales: Fit = |collection, sample| {
            let codec = Int8Codec::fit(sample[0].len(), sample).unwrap();
            assert!(collection
                .dense()
                .install_int8_codec(Arc::new(codec))
                .is_ok());
        };
        let pq = |mode: StorageMode| {
            declaration()
                .quantization(4, 4, TRAINING_SIZE, None, mode)
                .unwrap()
        };
        let scalar = declaration()
            .scalar_quantization(
                Int8Scale::PER_DIMENSION,
                TRAINING_SIZE,
                None,
                StorageMode::QuantizedOnly,
            )
            .unwrap();
        let kinds = [
            (
                "product quantized, keeping raw vectors",
                pq(StorageMode::QuantizedWithRaw),
                fit_codebook,
            ),
            (
                "product quantized, keeping codes alone",
                pq(StorageMode::QuantizedOnly),
                fit_codebook,
            ),
            ("scalar quantized", scalar, fit_scales),
        ];
        for (kind, config, fit) in kinds {
            let mut collection = Collection::build(declaration(), Some(config.clone()));
            fill(&collection, 200, false);
            names(
                &collection,
                "raw_collecting_for_training",
                &format!("{kind}, collecting"),
            );
            collection.set_training_threshold_reached(true);
            names(
                &collection,
                "raw_ready_for_training",
                &format!("{kind}, ready"),
            );
            fit(&collection, &vectors);
            names(
                &collection,
                "raw_trained_not_rebuilt",
                &format!("{kind}, fitted and not rebuilt"),
            );

            let active = Collection::build(declaration(), Some(config));
            fill(&active, TRAINING_SIZE, false);
            names(&active, "quantized_active", &format!("{kind}, active"));
        }
    }

    /// Under `cosine`, a vector whose `f32` sum of squares falls below the
    /// smallest normal `f32` is stored at unit length, as a record and as a
    /// query, whether its squares underflow in full or in part.
    #[test]
    fn a_cosine_vector_whose_squares_underflow_part_way_is_stored_at_unit_length() {
        let collection = Collection::build(
            Declaration::validate(2, "cosine", 4, 50, 100, vec![]).unwrap(),
            None,
        );
        for vector in [
            vec![3e-23_f32, 0.0],
            vec![3e-23, 3e-23],
            vec![1e-21, 2e-22],
            vec![1e-30, 0.0],
        ] {
            for (what, processed) in [
                (
                    "record",
                    collection.process_vector_for_space(vector.clone()),
                ),
                ("query", collection.validate_query(vector.clone()).unwrap()),
            ] {
                let norm = processed
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    (norm - 1.0).abs() < 1e-6,
                    "{what} {vector:?} is stored as {processed:?}, of norm {norm}"
                );
            }
        }
    }

    /// The counter behind generated ids follows an id `vec_N` with N at or
    /// below `GENERATED_ID_CEILING` and no other id, so it never wraps.
    #[test]
    fn the_counter_follows_a_generated_number_up_to_its_ceiling() {
        use super::{generated_number, GENERATED_ID_CEILING};
        assert_eq!(generated_number("vec_7"), Some(7));
        assert_eq!(generated_number("vec_0012"), Some(12));
        let ceiling = format!("vec_{GENERATED_ID_CEILING}");
        assert_eq!(generated_number(&ceiling), Some(GENERATED_ID_CEILING));
        let past = format!("vec_{}", GENERATED_ID_CEILING as u128 + 1);
        assert_eq!(generated_number(&past), None);
        assert_eq!(generated_number(&format!("vec_{}", u64::MAX)), None);
        for id in ["vec_", "vec_x", "vec_-1", "vector_3", "Vec_3", "vec_1.5"] {
            assert_eq!(generated_number(id), None, "{id}");
        }
        let collection = Collection::build(
            Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap(),
            None,
        );
        collection.follow_generated_id(&past);
        assert_eq!(collection.generate_id(), "vec_1");
        collection.follow_generated_id(&ceiling);
        assert_eq!(collection.generate_id(), past);
    }
}
