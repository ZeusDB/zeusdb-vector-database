//! The index, above the engine's floor and below the binding.
//!
//! [`Collection`] is the record set with its vector spaces over it, and every
//! operation the binding exposes is a method on it: building, adding,
//! searching, removing, rebuilding, saving and loading. The dense space is
//! this crate's index over the graph `zeusdb_vector_core` holds, behind the
//! seam that crate declares, and the sparse space is `zeusdb_vector_sparse`
//! behind the same seam. Beside them
//! are the rerank rule, being how far a quantized search over-fetches before
//! it rescores against raw vectors and how that depth is measured on the
//! index's own data, the lock rank registry, being every lock the index
//! holds with its place in the declared acquisition order, the persistence
//! of a saved directory, and the write-ahead journal beside one, being the
//! sink every mutation's record reaches and the recovery that replays it
//! back. Nothing here names Python. The binding
//! holds the `#[pyclass]` that wraps a `Collection` by value, parses every
//! argument, releases the interpreter lock around the call and converts what
//! comes back.
//!
//! Every configuration type a space is declared with is re-exported here,
//! so a caller declaring a space depends on this crate alone.
//!
//! The binding takes this crate as a path dependency and reaches it through
//! the `pub use` list below and the one public module, `locks`, whose ranks
//! are named by path at every lock's declaration. Every other module is
//! private. An item a module marks `pub` that this file does not re-export
//! is unreachable, and `unreachable_pub` below makes it a warning, which the
//! lint gate turns into a failure, so the surface cannot widen without a
//! line here.
//!
//! # Log records
//!
//! Every module here that emits a `tracing` record names its target as
//! `zeusdb_vector_database::...`, rather than taking this crate's name from
//! `module_path!()`, for the reason the crate root of zeusdb-vector-core
//! gives. See `LOG_TARGET` at the top of each file under `collection/` that
//! emits one, in `persistence.rs`, `persistence/repair.rs`, `journal.rs` and
//! `flusher.rs`.
//!
//! # Tests
//!
//! `cargo test -p zeusdb-vector-hnsw` compiles this crate, the engine's floor
//! and their dependencies alone.
#![warn(unreachable_pub)]
// A narrowing cast in this crate's library code states its bound in an
// `#[expect]` beside it, so a cast with no stated bound fails the lint gate,
// and an `#[expect]` whose cast is gone fails it too. Test code is left out.
#![cfg_attr(not(test), warn(clippy::cast_possible_truncation))]

/// The block that plans an insertion's record, and then the point a test
/// panics or pauses at once the plan is made and the index's read guard is
/// let go, `insert:after_plan`, under `cfg(test)` or the `pause-points`
/// feature. Without either, the expansion is the block alone, token for
/// token, so the build that ships compiles the block as it is written.
///
/// It is a macro defined here, ahead of `collection`, so that its one use in
/// `Collection::insert_one` changes two lines in place and adds none. Every
/// log record and every panic location carries its line, so a line added
/// above one changes what the wheel holds.
#[cfg(any(test, feature = "pause-points"))]
macro_rules! after_plan {
    ($plan:block) => {{
        let planned = $plan;
        zeusdb_vector_core::panic_at(zeusdb_vector_core::PanicPoint::InsertAfterPlan);
        planned
    }};
}
#[cfg(not(any(test, feature = "pause-points")))]
macro_rules! after_plan {
    ($plan:block) => {
        $plan
    };
}

mod collection;
mod flusher;
mod journal;
pub mod locks;
mod persistence;
mod rerank;

pub use collection::{
    Added, AdmitShape, Arm, ArmPlan, Collection, Declaration, DenseConfig, FieldRef, HitRef,
    Identity, IdentityRecord, Int8Scale, JournalStatus, Listing, OperationSink, Page, ParsedRecord,
    ParsedRecords, Plan, QuantizationConfig, QuantizationReport, QuantizationScheme,
    QuantizerReport, Query, QueryHit, QueryHits, RebuildPlan, RecordView, SpaceConfig, SparseHalf,
    SparseHits, StorageMode, TextConfig, DEFAULT_FETCH_PER_K, DEFAULT_SPACE, MAX_ARMS,
};
// The rule a panic inside a call keeps. A call on an index goes through
// `Collection::run`, and a call with no index to stop through this.
pub use collection::run_without_index;
#[cfg(test)]
pub use flusher::Watch;
pub use journal::{
    directory_of, journal_path, CheckpointTaken, Damage, Durability, JournalPolicy, JournalSink,
    Note, Recovery, Repair, Replaced, JOURNAL_SUFFIX,
};
pub use rerank::{
    calibrate_rerank_from_sample, default_rerank_fetch, prepare_reconstruction, raw_distance_fn,
    reconstruction_needs_unit, requested_rerank_fetch, rerank_fetch_ceiling, rescore_candidate,
    take_best, Named, RawVectors, RerankCalibration, RerankPlan, SearchParams,
    DEFAULT_RERANK_CORPUS_DIVISOR, RERANK_CALIBRATION_PAGES, RERANK_CALIBRATION_TOP_K,
};
pub use zeusdb_vector_core::{
    kill_arm, kill_disarm, CommitMode, Contribution, Cost, Fusion, IdfScope, JournalDamage,
    Operation, OperationKind, SpaceKind, SpaceName, DEFAULT_RRF_K,
};
pub use zeusdb_vector_sparse::{SparseConfig, Unlink, Weighting};
pub use zeusdb_vector_text::{SimpleTokenizer, TermDictionary, Tokenizer, TokenizerConfig};

// The test build's allocator, which holds every request to a ceiling and a
// fuzzer's reads to a bound. See `zeusdb_vector_core::test_support`.
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: zeusdb_vector_core::test_support::Bounded =
    zeusdb_vector_core::test_support::Bounded;
