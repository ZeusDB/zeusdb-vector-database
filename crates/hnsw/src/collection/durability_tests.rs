//! The three durability policies, the thread the interval one syncs from,
//! and what a commit that fails leaves.
//!
//! Nothing here kills a process; that is `crash_tests`. What is here is the
//! rest of the contract a caller acts on: that the interval policy's thread
//! works exactly as long as the collection lives and does nothing while the
//! journal is clean, that a failed commit is withdrawn from the journal or,
//! where neither an abort nor a cut back lands, named in its refusal as one
//! whose records may come back after a crash, and refuses everything after
//! it until a checkpoint commits, which alone clears a failed sync of that
//! thread, that a checkpoint needs a journal and its status names the
//! sequence the directory in place holds, that a load that would checkpoint
//! past an abort opens read only where a sparse space's name leads outside
//! the directory, and that a recovery takes the tokenizer a text layer was
//! declared with.
//!
//! A device fault cannot be produced on demand, so a failure is injected
//! through a journal directory that fails a chosen write, sync or cut; see
//! `journal_support`.

#![allow(clippy::disallowed_types)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use zeusdb_vector_core::{Error, IdfScope, SEGMENT_HEADER_BYTES};
use zeusdb_vector_sparse::SparseConfig;
use zeusdb_vector_text::Tokenizer;

use super::journal_support::{
    copy_journaled, damaged_journal, expected_of, files_under, manifest, resized, rewrite_manifest,
    sink_over, Faults, FaultyStorage, Segments, TempDir, SYNC_LIMIT,
};
use super::{Added, Collection, Declaration, ParsedRecord, SparseHalf};
use crate::journal::{journal_path, CheckpointTaken, Durability, JournalPolicy};
use crate::Watch;

// ============================================================================
// FIXTURES
// ============================================================================

fn declaration() -> Declaration {
    Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap()
}

fn record(i: usize) -> ParsedRecord {
    ParsedRecord {
        id: format!("r{i}"),
        vector: vec![i as f32 * 0.25, (i % 5) as f32],
        sparse: None,
        metadata: HashMap::from([("i".to_string(), json!(i))]),
    }
}

fn try_add(collection: &Collection, range: std::ops::Range<usize>) -> Added {
    collection.add_records(range.map(record).collect(), vec![], false)
}

fn add(collection: &Collection, range: std::ops::Range<usize>) {
    let added = try_add(collection, range);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
}

fn ids(collection: &Collection) -> Vec<String> {
    let mut out: Vec<String> = collection
        .ids()
        .iter()
        .map(|(_, id)| id.to_string())
        .collect();
    out.sort();
    out
}

fn recover(path: &Path, durability: Durability) -> (Collection, crate::Recovery) {
    Collection::recover(path.to_str().unwrap(), None, durability).unwrap()
}

/// Wait for `condition`, up to `limit`.
fn wait_for(limit: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if condition() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    condition()
}

/// A collection journaled at `path` through a journal directory whose
/// faults the test arms, with the empty checkpoint written, and the faults.
fn faulty(path: &Path, durability: Durability) -> (Collection, Arc<Faults>) {
    let collection = Collection::build(declaration(), None);
    let storage = FaultyStorage::at(path);
    let faults = storage.faults.clone();
    let sink = sink_over(&storage, path, collection.collection_id(), durability);
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    (collection, faults)
}

/// What the journal beside `path` holds, read by hand.
fn journal_holds(path: &Path) -> (usize, usize, usize) {
    let segments = Segments::of(path);
    let contents = segments.read(&expected_of(path)).unwrap();
    (contents.committed(), contents.withdrawn(), contents.aborts)
}

/// The sparse space `terms` of the directory at `copy` renamed to lead
/// outside the directory, its file moved where a save of that name puts it,
/// being a folder `escape` beside the directory, and the manifest made to
/// agree.
fn lead_the_space_outside(copy: &Path) {
    let config = copy.join("config.json");
    let mut declared: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
    declared["spaces"][0]["name"] = json!("../../escape");
    std::fs::write(&config, serde_json::to_string_pretty(&declared).unwrap()).unwrap();
    let from = "spaces/terms/postings.zdbsparse";
    let to = "spaces/../../escape/postings.zdbsparse";
    // The folder spaces stays, as a save of that name leaves it, since a system
    // that resolves a part `..` of a path through the folder before it needs
    // that folder to be there.
    let escape = copy.parent().unwrap().join("escape");
    std::fs::create_dir_all(&escape).unwrap();
    std::fs::rename(copy.join(from), escape.join("postings.zdbsparse")).unwrap();
    std::fs::remove_dir(copy.join("spaces").join("terms")).unwrap();
    let bytes = std::fs::read(&config).unwrap();
    rewrite_manifest(copy, |manifest| {
        for entry in manifest["files_included"].as_array_mut().unwrap() {
            if entry == from {
                *entry = json!(to);
            }
        }
        let digests = manifest["file_digests"].as_object_mut().unwrap();
        let moved = digests.remove(from).unwrap();
        digests.insert(to.to_string(), moved);
        digests["config.json"]["bytes"] = json!(bytes.len());
        digests["config.json"]["checksum"] =
            json!(format!("{:016x}", zeusdb_vector_core::checksum_of(&bytes)));
        resized(manifest);
    });
}

/// A journal holding an abort, beside a directory whose sparse space's name
/// leads outside it, opens read only, since the load would checkpoint past
/// the abort and the checkpoint would put the space's files outside the
/// directory. The load writes nothing but its lock file, the collection
/// refuses a checkpoint and every change in the refusal's words, and the
/// warning the load gives names the refusal and every call it refuses.
#[test]
fn a_load_that_would_checkpoint_past_an_abort_opens_read_only_where_the_space_name_leads_outside() {
    let temp = TempDir::new("abort-outside");
    let path = temp.at("fault.zdb");
    let declaration = declaration()
        .with_sparse("terms", SparseConfig::default())
        .unwrap();
    let collection = Collection::build(declaration, None);
    let storage = FaultyStorage::at(&path);
    let faults = storage.faults.clone();
    let sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    );
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 0..4);
    faults.syncs.arm(0, 1);
    assert_eq!(try_add(&collection, 4..8).total_errors, 4);
    assert_eq!(
        journal_holds(&path),
        (4, 4, 1),
        "four committed, four withdrawn"
    );
    let copy = copy_journaled(&path, "outside.zdb");
    drop(collection);
    lead_the_space_outside(&copy);
    let unlocked = |files: Vec<(std::path::PathBuf, Vec<u8>)>| {
        files
            .into_iter()
            .filter(|(file, _)| file.extension().is_none_or(|suffix| suffix != "zdblock"))
            .collect::<Vec<_>>()
    };
    let before = unlocked(files_under(&[&temp.0]));

    let (loaded, report) = recover(&copy, Durability::NoSync);
    let reason = report.read_only.clone().unwrap_or_default();
    assert!(
        reason.contains("is named '../../escape', which leads outside the directory a save writes"),
        "the load opens read only for the name, got {:?}",
        report.read_only
    );
    assert_eq!(
        report.checkpoint_taken, None,
        "the load takes no checkpoint"
    );
    assert_eq!((report.replayed, report.withdrawn), (4, 4));
    assert_eq!(
        report.read_only_warning("outside.zdb"),
        Some(format!(
            "The directory outside.zdb was opened read only. {reason} It stays at format {}, \
             and 4 records of its journal were replayed in memory. Every change, checkpoint, \
             save, journal and backup is refused in the words above.",
            report.format_version
        ))
    );
    assert_eq!(loaded.len(), 4);
    match loaded.checkpoint() {
        Err(error) if error.to_string() == reason => {}
        other => panic!("expected the name's refusal, got {other:?}"),
    }
    let refused = try_add(&loaded, 10..11);
    assert_eq!(refused.total_errors, 1);
    assert!(refused.errors[0].contains(&reason), "{}", refused.errors[0]);
    drop(loaded);
    assert_eq!(
        unlocked(files_under(&[&temp.0])),
        before,
        "nothing but the lock file was written"
    );
}

/// A repair of a damaged journal, beside a directory whose sparse space's
/// name leads outside it, opens read only before it sets anything aside,
/// since its checkpoint would put the space's files outside the directory,
/// and the warning it gives names the refusal and every call it refuses.
#[test]
fn a_repair_where_the_space_name_leads_outside_warns_in_the_words_of_the_name() {
    let temp = TempDir::new("repair-outside");
    let path = temp.at("index.zdb");
    let declaration = declaration()
        .with_sparse("terms", SparseConfig::default())
        .unwrap();
    damaged_journal(&path, "corrupt", declaration, record);
    lead_the_space_outside(&path);
    let (_, report) = Collection::recover_with(
        path.to_str().unwrap(),
        None,
        JournalPolicy::Repair(Durability::PerCall),
    )
    .unwrap();
    let reason = report.read_only.clone().unwrap_or_default();
    assert!(
        reason.contains("is named '../../escape', which leads outside the directory a save writes"),
        "{reason}"
    );
    let warning = report
        .repair_warning("index.zdb")
        .expect("the repair warns");
    assert!(
        warning.starts_with("The journal of the directory index.zdb was damaged at byte "),
        "{warning}"
    );
    assert!(
        warning.ends_with(&format!(
            " left out of the replay. The directory was opened read only. {reason} Nothing on \
             the medium changed, and every change, checkpoint, save, journal and backup is \
             refused."
        )),
        "{warning}"
    );
}

// ============================================================================
// THE INTERVAL THREAD
// ============================================================================

/// The thread works exactly as long as the collection lives. The watch upgrades
/// while either the sink or the thread holds the shared state, and the
/// drop joins the thread, so the watch failing after the drop proves both
/// have let go and that nothing the thread would still write is in flight.
#[test]
fn the_interval_threads_lifetime_is_the_collections() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("lifetime.zdb");
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(
            path.to_str().unwrap(),
            Durability::PerInterval(Duration::from_millis(5)),
        )
        .unwrap();
    let watch = collection
        .flusher_watch()
        .expect("the interval policy runs a thread");
    assert!(watch.alive());
    add(&collection, 0..3);
    drop(collection);
    assert!(
        !watch.alive(),
        "the sink and the thread both let go of the state when the collection was dropped"
    );

    // What the thread synced as it stopped is on the disk, and the
    // recovery starts a thread of its own that stops with the recovered
    // collection the same way.
    let (recovered, report) = recover(&path, Durability::PerInterval(Duration::from_millis(5)));
    assert_eq!(report.replayed, 3);
    assert_eq!(recovered.len(), 3);
    let watch = recovered.flusher_watch().unwrap();
    assert!(watch.alive());
    drop(recovered);
    assert!(!watch.alive());

    // No thread under the other two policies.
    let plain = Collection::build(declaration(), None);
    plain
        .journal_to(temp.at("call.zdb").to_str().unwrap(), Durability::PerCall)
        .unwrap();
    assert!(plain.flusher_watch().is_none());
    let (none, _) = recover(&path, Durability::NoSync);
    assert!(none.flusher_watch().is_none());
}

/// A clean journal costs no sync. The thread sleeps until a commit dirties
/// it, syncs once an interval while it is dirty, and goes back to sleep, and
/// a checkpoint that syncs the journal itself leaves it nothing to do.
///
/// The syncs counted are the thread's, through the faulty storage, and the
/// count is read once the collection is dropped, which joins the thread, so
/// it holds every sync the thread made. One commit costs one sync. The
/// thread clears the mark before it syncs, so commits made while its sync is
/// held at the gate cost one sync more between them, however many they are.
/// On a collection whose interval is an hour the thread is still waiting it
/// out when the checkpoint runs, and the checkpoint leaves the mark clean.
#[test]
fn the_interval_thread_syncs_nothing_while_the_file_is_clean() {
    let temp = TempDir::new("durability-tests");
    let (collection, faults) = faulty(
        &temp.at("clean.zdb"),
        Durability::PerInterval(Duration::from_millis(5)),
    );
    let syncs = &faults.thread_syncs;
    assert_eq!(
        syncs.begun(),
        0,
        "a collection no call has written syncs nothing"
    );

    // One commit, one sync.
    add(&collection, 0..1);
    assert!(
        syncs.wait_ended(0).is_some(),
        "the thread synced no commit within {SYNC_LIMIT:?}, so it hung"
    );

    // A sync held at the gate, and four commits made while it is held.
    syncs.close();
    add(&collection, 1..2);
    assert!(
        syncs.wait_begun(1).is_some(),
        "the thread began no sync of the second commit within {SYNC_LIMIT:?}, so it hung"
    );
    for i in 2..6 {
        add(&collection, i..i + 1);
    }
    syncs.open();
    assert!(
        syncs.wait_ended(2).is_some(),
        "the thread synced nothing the four commits left within {SYNC_LIMIT:?}, so it hung"
    );

    // Nothing is left dirty, so the checkpoint leaves the thread nothing to
    // do, and the drop finds nothing to sync.
    collection.checkpoint().unwrap();
    assert_eq!(
        collection.journal_sequence(),
        12,
        "six calls of one record, each with its commit"
    );
    drop(collection);
    assert_eq!(
        (syncs.begun(), syncs.ended()),
        (3, 3),
        "the thread syncs once for each commit that finds the file clean"
    );
    assert!(
        !syncs.timed_out(),
        "no sync waited at the gate for its whole limit"
    );

    // An interval of an hour, so the thread is waiting it out when the
    // checkpoint marks the file clean.
    let (collection, _faults) = faulty(
        &temp.at("checkpoint.zdb"),
        Durability::PerInterval(Duration::from_secs(3600)),
    );
    let watch = collection.flusher_watch().unwrap();
    add(&collection, 0..1);
    collection.checkpoint().unwrap();
    assert_eq!(
        watch.is_dirty(),
        Some(false),
        "the checkpoint left the thread nothing to sync"
    );
}

// ============================================================================
// A COMMIT THAT FAILS
// ============================================================================

/// Withdraw and hold, under the per-call policy. A commit whose sync fails
/// refuses its call, and the journal holds an abort after the call's
/// records. Every later mutation is refused naming `checkpoint()` and the
/// withdrawal. A copy recovers the four records the collection holds and
/// not the four it refused, at the live id counter, and its load takes a
/// checkpoint past the abort. `checkpoint()` then clears the fault, and the
/// segment holding the abort goes with it.
#[test]
fn a_commit_whose_sync_fails_is_withdrawn_and_refuses_everything_after_until_a_checkpoint() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("fault.zdb");
    let (collection, faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..4);
    assert_eq!(collection.id_counter(), 4);

    // The commit that fails. Every record of the batch is refused with the
    // sink's own error, saying the call was withdrawn, none is installed,
    // and the ids stay issued.
    faults.syncs.arm(0, 1);
    let failed = try_add(&collection, 4..8);
    assert_eq!(failed.inserted.len(), 0);
    assert_eq!(failed.total_errors, 4);
    for (i, error) in failed.errors.iter().enumerate() {
        assert!(
            error.starts_with(&format!("Vector r{}: RuntimeError: ", i + 4)),
            "{error}"
        );
        assert!(error.contains("injected: the device refused it"), "{error}");
        assert!(error.contains("withdrawn by an abort record"), "{error}");
    }
    assert_eq!(collection.len(), 4);
    assert!(!collection.contains("r4"));
    assert_eq!(collection.id_counter(), 8, "the ids stay issued");
    assert_eq!(
        journal_holds(&path),
        (4, 4, 1),
        "four committed, four withdrawn"
    );

    // A retry, and every other mutation, is refused naming the sequence,
    // the withdrawal and the checkpoint, and issues nothing. Four inserts
    // and a commit, then four inserts, a commit and the abort, reach 11.
    let retry = try_add(&collection, 4..5);
    assert_eq!(retry.total_errors, 1);
    for words in [
        "failed at sequence 11",
        "withdrawn by an abort record",
        "checkpoint()",
    ] {
        assert!(retry.errors[0].contains(words), "{}", retry.errors[0]);
    }
    assert_eq!(
        collection.id_counter(),
        8,
        "a refused record takes its id back"
    );
    match collection.remove_points(&["r0".to_string()]) {
        Err(Error::JournalCommitFailed { sequence: 11, .. }) => {}
        other => panic!("expected the fault, got {other:?}"),
    }
    assert!(collection.contains("r0"));
    match collection.update_metadata("r0", HashMap::from([("i".to_string(), json!(99))])) {
        Err(Error::JournalCommitFailed { sequence: 11, .. }) => {}
        other => panic!("expected the fault, got {other:?}"),
    }
    match collection.clear() {
        Err(Error::JournalCommitFailed { sequence: 11, .. }) => {}
        other => panic!("expected the fault, got {other:?}"),
    }
    assert_eq!(collection.len(), 4);

    // What a crash here recovers: the four the collection holds and none
    // of the four it refused, and the ids the refused records took stay
    // taken. The load meets the abort and checkpoints past it.
    let copy = copy_journaled(&path, "fault-crashed.zdb");
    let (crashed, report) = recover(&copy, Durability::NoSync);
    assert_eq!(report.replayed, 4);
    assert_eq!(report.withdrawn, 4);
    assert_eq!(
        report.checkpoint_taken,
        Some(CheckpointTaken::Abort),
        "the load checkpointed past the abort"
    );
    assert_eq!(crashed.len(), 4);
    assert!(!crashed.contains("r4") && !crashed.contains("r7"));
    assert_eq!(crashed.id_counter(), collection.id_counter());
    drop(crashed);
    let segments = Segments::of(&copy);
    assert_eq!(segments.numbers.len(), 1);
    let contents = segments.read(&expected_of(&copy)).unwrap();
    assert_eq!((contents.records.len(), contents.aborts), (0, 0));
    assert_eq!(manifest(&copy)["journal"]["sequence"], json!(11));

    // The checkpoint clears the fault. Its directory holds what the
    // collection holds, and the segment holding the abort goes.
    collection.checkpoint().unwrap();
    assert_eq!(collection.journal_sequence(), 11);
    assert_eq!(Segments::of(&path).numbers, vec![12]);
    assert_eq!(collection.len(), 4);
    add(&collection, 8..10);
    assert_eq!(collection.id_counter(), 10);
    collection.remove_points(&["r0".to_string()]).unwrap();
    let before = ids(&collection);
    drop(collection);

    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(report.checkpoint_sequence, 11);
    assert_eq!(report.replayed, 3, "two inserts and a removal");
    assert_eq!(ids(&recovered), before);
    assert!(
        !recovered.contains("r4"),
        "the refused records are gone for good"
    );
    assert_eq!(recovered.id_counter(), 10);
}

/// Withdraw and hold, where the abort itself cannot be written. The segment
/// is cut back to the boundary, so a copy recovers without the refused
/// records and the segment holds none of their bytes. The fault stands.
#[test]
fn a_commit_whose_abort_cannot_be_written_is_cut_back() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("cut.zdb");
    let (collection, faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..4);
    let boundary = Segments::of(&path).total_bytes();

    // The four inserts and the commit record go through, the commit's sync
    // fails, and the abort's write, the call's sixth, fails.
    faults.writes.arm(5, 1);
    faults.syncs.arm(0, 1);
    let failed = try_add(&collection, 4..8);
    assert_eq!(failed.total_errors, 4);
    assert!(
        failed.errors[0].contains("cut from the journal"),
        "{}",
        failed.errors[0]
    );
    assert_eq!(
        Segments::of(&path).total_bytes(),
        boundary,
        "no byte of the call is left"
    );
    assert_eq!(journal_holds(&path), (4, 0, 0));
    assert!(try_add(&collection, 8..9).errors[0].contains("checkpoint()"));

    let copy = copy_journaled(&path, "cut-crashed.zdb");
    let (crashed, report) = recover(&copy, Durability::NoSync);
    assert_eq!(report.replayed, 4);
    assert_eq!(report.withdrawn, 0);
    assert_eq!(
        report.checkpoint_taken, None,
        "nothing in the journal says a commit failed"
    );
    assert_eq!(ids(&crashed), ids(&collection));

    collection.checkpoint().unwrap();
    add(&collection, 8..9);
}

/// Withdraw and hold, where the sync, the abort and the cut back all fail.
/// The message says the refused records may come back after a crash until a
/// checkpoint, and they do: a copy taken then holds them. A copy taken after
/// `checkpoint()` does not, since the checkpoint writes the collection from
/// memory and deletes the segment that held them.
#[test]
fn a_commit_whose_abort_and_cut_both_fail_says_its_records_may_come_back() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("neither.zdb");
    let (collection, faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..4);

    // The commit's sync fails, the abort's write fails, and both the cut of
    // the half abort and the cut back to the boundary fail.
    faults.syncs.arm(0, 1);
    faults.writes.arm(5, 1);
    faults.cuts.arm(0, 2);
    let failed = try_add(&collection, 4..8);
    assert_eq!(failed.total_errors, 4);
    assert!(
        failed.errors[0].contains("may come back after a crash until a checkpoint"),
        "{}",
        failed.errors[0]
    );
    let early = copy_journaled(&path, "neither-early.zdb");
    let (crashed, report) = recover(&early, Durability::NoSync);
    assert_eq!(
        report.replayed, 8,
        "the refused records came back, as the message said"
    );
    assert_eq!(crashed.len(), 8);
    drop(crashed);

    collection.checkpoint().unwrap();
    let late = copy_journaled(&path, "neither-late.zdb");
    let (recovered, report) = recover(&late, Durability::NoSync);
    assert_eq!(report.replayed, 0);
    assert_eq!(ids(&recovered), ids(&collection));
    assert_eq!(recovered.len(), 4);
    add(&collection, 8..9);
}

/// A checkpoint whose sync of the old segment fails still commits, writes
/// the collection from memory and clears the fault, whether the fault was
/// there before or the failed sync is the first failure.
#[test]
fn a_checkpoint_runs_through_a_failed_sync_and_clears_the_fault() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("through.zdb");
    let (collection, faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..4);
    faults.syncs.arm(0, 1);
    assert_eq!(try_add(&collection, 4..6).total_errors, 2);

    // The fault stands and the checkpoint's own sync fails as well.
    faults.syncs.arm(0, 1);
    collection.checkpoint().unwrap();
    add(&collection, 6..8);
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(ids(&recovered), before);
    assert_eq!(report.replayed, 2);
    drop(recovered);

    // Under the policy that never syncs, the checkpoint's sync is the first
    // to fail.
    let path = temp.at("through-none.zdb");
    let (collection, faults) = faulty(&path, Durability::NoSync);
    add(&collection, 0..5);
    faults.syncs.arm(0, 1);
    collection.checkpoint().unwrap();
    add(&collection, 5..6);
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(ids(&recovered), before);
    assert_eq!(report.checkpoint_sequence, 6);
    assert_eq!(report.replayed, 1);
}

/// Under the interval policy, a sync the thread could not complete refuses
/// and withdraws the next call, by an abort with no commit before it, and
/// the fault stands until `checkpoint()`. The call before it was committed
/// and acknowledged, so a process that stops keeps it. The fault is armed
/// once the thread has synced the first call, so the failing sync is the
/// one of the second, and the third call is made once the thread holds the
/// failure.
#[test]
fn a_failed_sync_of_the_interval_thread_withdraws_the_next_call() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("interval-fault.zdb");
    let (collection, faults) = faulty(&path, Durability::PerInterval(Duration::from_millis(5)));
    let watch = collection.flusher_watch().unwrap();
    add(&collection, 0..2);
    assert!(
        faults.thread_syncs.wait_ended(0).is_some(),
        "the thread synced no commit within {SYNC_LIMIT:?}, so it hung"
    );
    faults.syncs.arm(0, 1);
    add(&collection, 2..3);
    assert!(
        wait_for(SYNC_LIMIT, || watch.holds_failure() == Some(true)),
        "the thread recorded no failed sync within {SYNC_LIMIT:?}, so it hung"
    );
    let failed = try_add(&collection, 3..4);
    assert_eq!(failed.total_errors, 1);
    assert!(
        failed.errors[0].contains("withdrawn by an abort record"),
        "{}",
        failed.errors[0]
    );
    assert!(try_add(&collection, 4..5).errors[0].contains("checkpoint()"));
    assert_eq!(journal_holds(&path), (3, 1, 1));

    let copy = copy_journaled(&path, "interval-crashed.zdb");
    let (crashed, report) = recover(&copy, Durability::NoSync);
    assert_eq!(report.replayed, 3);
    assert_eq!(report.withdrawn, 1);
    assert_eq!(crashed.len(), 3);
    drop(crashed);

    collection.checkpoint().unwrap();
    add(&collection, 4..6);
    assert_eq!(collection.len(), 5);
}

// ============================================================================
// A FAILED SYNC OF THE INTERVAL THREAD AND WHAT CLEARS IT
// ============================================================================

/// A collection journaled at `path` under the interval policy at five
/// milliseconds whose thread holds a failed sync that no call has met: the
/// thread synced the first call, and its sync of the second failed.
fn holding_a_failure(path: &Path) -> (Collection, Arc<Faults>, Watch) {
    let (collection, faults) = faulty(path, Durability::PerInterval(Duration::from_millis(5)));
    let watch = collection.flusher_watch().unwrap();
    add(&collection, 0..2);
    assert!(
        faults.thread_syncs.wait_ended(0).is_some(),
        "the thread synced no commit within {SYNC_LIMIT:?}, so it hung"
    );
    faults.syncs.arm(0, 1);
    add(&collection, 2..3);
    assert!(
        wait_for(SYNC_LIMIT, || watch.holds_failure() == Some(true)),
        "the thread recorded no failed sync within {SYNC_LIMIT:?}, so it hung"
    );
    (collection, faults, watch)
}

/// A checkpoint that commits while the thread is inside a sync of the
/// segment the checkpoint replaces discards that sync's failure, since the
/// directory it wrote holds every record the segment held, so the next call
/// is taken.
///
/// The thread's second sync is held at the gate. The checkpoint runs on a
/// thread of its own, and once it is past its own sync, by returning or by
/// waiting at its roll for the held sync to end, one failed sync is armed
/// and the gate is opened, so the held sync is the one that fails. The
/// thread has dealt with that sync once the checkpoint has waited for it,
/// or once the thread holds its failure.
#[test]
fn a_failed_sync_of_a_segment_the_checkpoint_replaced_refuses_nothing() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("replaced.zdb");
    let (collection, faults) = faulty(&path, Durability::PerInterval(Duration::from_millis(5)));
    let watch = collection.flusher_watch().unwrap();
    let syncs = &faults.thread_syncs;
    add(&collection, 0..2);
    assert!(
        syncs.wait_ended(0).is_some(),
        "the thread synced no commit within {SYNC_LIMIT:?}, so it hung"
    );
    syncs.close();
    add(&collection, 2..3);
    assert!(
        syncs.wait_begun(1).is_some(),
        "the thread began no sync of the second call within {SYNC_LIMIT:?}, so it hung"
    );
    let waited = std::thread::scope(|scope| {
        let checkpoint = scope.spawn(|| collection.checkpoint());
        let past_its_sync = wait_for(SYNC_LIMIT, || {
            checkpoint.is_finished() || watch.roll_waits() == Some(true)
        });
        let waited = watch.roll_waits() == Some(true);
        faults.syncs.arm(0, 1);
        syncs.open();
        assert!(
            past_its_sync,
            "the checkpoint neither returned nor waited for the held sync within \
             {SYNC_LIMIT:?}, so it hung"
        );
        checkpoint.join().unwrap().expect("the checkpoint commits");
        waited
    });
    assert!(
        waited || wait_for(SYNC_LIMIT, || watch.holds_failure() == Some(true)),
        "the thread recorded nothing of the held sync within {SYNC_LIMIT:?}, so it hung"
    );
    assert!(faults.syncs.spent(), "the held sync is the one that failed");
    assert_eq!(
        collection.journal_sequence(),
        5,
        "the checkpoint holds both calls, so every record of the segment the held sync was of"
    );
    let added = try_add(&collection, 3..5);
    assert_eq!(
        added.total_errors, 0,
        "a failed sync of a segment the checkpoint replaced refuses nothing: {:?}",
        added.errors
    );
    assert!(
        !syncs.timed_out(),
        "no sync waited at the gate for its whole limit"
    );
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(report.replayed, 2);
    assert_eq!(ids(&recovered), before);
}

/// A backup's own sync clears nothing. With a failed sync of the thread
/// held, a backup writes its copy, which holds every record the collection
/// holds, and the next call is refused and withdrawn as it is without the
/// backup, since only a checkpoint that commits clears a failed sync. The
/// checkpoint after it clears the failure, and the call after that is taken.
#[test]
fn a_backup_writes_its_copy_and_leaves_a_failed_sync_of_the_thread_held() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("backup-held.zdb");
    let (collection, _faults, watch) = holding_a_failure(&path);
    let target = temp.at("backup-held-copy.zdb");
    collection
        .backup(target.to_str().unwrap())
        .expect("a backup is not a mutation, and writes its copy");
    let refused = try_add(&collection, 3..4);
    assert_eq!(
        refused.total_errors, 1,
        "the call after the backup is refused: {:?}",
        refused.errors
    );
    assert!(
        refused.errors[0].contains("withdrawn by an abort record"),
        "{}",
        refused.errors[0]
    );
    let copy = Collection::load(target.to_str().unwrap()).unwrap();
    assert_eq!(
        ids(&copy),
        ["r0", "r1", "r2"],
        "the copy holds every record the collection holds"
    );
    collection.checkpoint().unwrap();
    assert_eq!(watch.holds_failure(), Some(false));
    add(&collection, 4..5);
    assert_eq!(ids(&collection), ["r0", "r1", "r2", "r4"]);
}

/// A checkpoint whose own sync succeeds and whose save then fails commits
/// nothing, so a failed sync of the thread it found held stays held and the
/// next call is refused. A file where the save stages its directory fails
/// the save once the journal is synced. With the file gone, the checkpoint
/// commits and the call after it is taken.
#[test]
fn a_checkpoint_whose_save_fails_leaves_a_failed_sync_of_the_thread_held() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("unsaved.zdb");
    let (collection, _faults, watch) = holding_a_failure(&path);
    let staging = temp.at("unsaved.zdb.zdbtmp");
    std::fs::write(&staging, b"a file where the staging directory goes").unwrap();
    match collection.checkpoint() {
        Err(Error::RemoveTreeFailed { .. }) => {}
        other => panic!("expected the save to fail at its staging directory, got {other:?}"),
    }
    let refused = try_add(&collection, 3..4);
    assert_eq!(
        refused.total_errors, 1,
        "the call after a checkpoint whose save failed is refused: {:?}",
        refused.errors
    );
    std::fs::remove_file(&staging).unwrap();
    collection.checkpoint().unwrap();
    assert_eq!(watch.holds_failure(), Some(false));
    add(&collection, 4..5);
    assert_eq!(ids(&collection), ["r0", "r1", "r2", "r4"]);
}

/// A checkpoint that commits after the thread recorded a failed sync clears
/// it, since the directory it wrote holds every record the collection
/// holds, and the calls after it are taken. A recovery holds every record of
/// every call that was taken.
#[test]
fn a_checkpoint_that_commits_clears_a_failed_sync_of_the_thread() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("cleared.zdb");
    let (collection, _faults, watch) = holding_a_failure(&path);
    collection.checkpoint().unwrap();
    assert_eq!(
        watch.holds_failure(),
        Some(false),
        "the checkpoint that committed cleared the failed sync"
    );
    add(&collection, 3..5);
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(report.replayed, 2);
    assert_eq!(ids(&recovered), before);
}

/// A failed sync of the thread refuses the next call in the words of that
/// sync, followed by what the withdrawal achieved, and every later mutation
/// in the words of the fault the refused call left, which name the sequence
/// that call reached and `checkpoint()`.
#[test]
fn a_failed_sync_of_the_thread_refuses_in_the_words_of_the_sync() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("words.zdb");
    let (collection, _faults, _watch) = holding_a_failure(&path);
    let sync = format!(
        "Failed to sync the journal {}: injected: the device refused it. The call's records \
         were withdrawn by an abort record, so they never come back after a crash.",
        journal_path(&path).unwrap().display()
    );
    let first = try_add(&collection, 3..4);
    assert_eq!(first.errors, [format!("Vector r3: RuntimeError: {sync}")]);
    // Two inserts and a commit, an insert and a commit, and the refused
    // call's insert and its abort reach sequence 7.
    let fault = format!(
        "The journal's commit failed at sequence 7: {sync} A failed sync may also have lost \
         records of earlier calls that the device had not yet written, so nothing more is \
         recorded until a checkpoint writes the collection from memory. Call checkpoint()."
    );
    let later = try_add(&collection, 4..5);
    assert_eq!(later.errors, [format!("Vector r4: RuntimeError: {fault}")]);
    match collection.remove_points(&["r0".to_string()]) {
        Err(error) => assert_eq!(error.to_string(), fault),
        Ok(removed) => panic!("the removal was taken: {removed:?}"),
    }
}

/// A backup whose sync fails writes its copy and leaves the fault, so every
/// later mutation is refused in the words of that sync, one full stop, and
/// the fault's own sentences, which name the sequence the journal reached
/// and `checkpoint()`.
#[test]
fn a_backup_whose_sync_fails_refuses_with_one_full_stop_after_the_sync() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("backup-sync.zdb");
    let (collection, faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..1);
    faults.syncs.arm(0, 1);
    collection
        .backup(temp.at("backup-sync-copy.zdb").to_str().unwrap())
        .expect("a backup whose sync fails writes its copy");
    // An insert and a commit reach sequence 2.
    let fault = format!(
        "The journal's commit failed at sequence 2: Failed to sync the journal {}: injected: \
         the device refused it. A failed sync may also have lost records of earlier calls \
         that the device had not yet written, so nothing more is recorded until a checkpoint \
         writes the collection from memory. Call checkpoint().",
        journal_path(&path).unwrap().display()
    );
    let refused = try_add(&collection, 1..2);
    assert_eq!(
        refused.errors,
        [format!("Vector r1: RuntimeError: {fault}")]
    );
    match collection.remove_points(&["r0".to_string()]) {
        Err(error) => assert_eq!(error.to_string(), fault),
        Ok(removed) => panic!("the removal was taken: {removed:?}"),
    }
}

/// A wakeup that is not the stop's does not end the thread's interval, so
/// the thread syncs once an interval however it is woken, and the stop ends
/// the interval at once.
///
/// The interval is an hour, so none ends inside the test. Once one call has
/// dirtied the file, the thread holds the state at its wait for the
/// interval, which the watch counts. The test wakes it with nothing changed,
/// and once the thread has held the state again the file is still dirty and
/// no sync has begun. The drop then stops the thread, which syncs what the
/// call left before it exits.
#[test]
fn a_wakeup_that_is_not_the_stops_keeps_the_thread_to_its_interval() {
    let temp = TempDir::new("durability-tests");
    let (collection, faults) = faulty(
        &temp.at("woken.zdb"),
        Durability::PerInterval(Duration::from_secs(3600)),
    );
    let watch = collection.flusher_watch().unwrap();
    let syncs = &faults.thread_syncs;
    add(&collection, 0..1);
    assert!(
        wait_for(SYNC_LIMIT, || watch.interval_checks() >= Some(1)),
        "the thread began no interval within {SYNC_LIMIT:?}, so it hung"
    );
    watch.wake();
    assert!(
        wait_for(SYNC_LIMIT, || watch.interval_checks() >= Some(2)),
        "the thread did not wake within {SYNC_LIMIT:?}, so it hung"
    );
    assert_eq!(
        watch.is_dirty(),
        Some(true),
        "a wakeup that is not the stop's leaves the interval running"
    );
    assert_eq!(syncs.begun(), 0, "no sync begins inside the interval");
    drop(collection);
    assert_eq!(
        (syncs.begun(), syncs.ended()),
        (1, 1),
        "the stop ended the interval, and the thread synced what the call left"
    );
}

// ============================================================================
// THE CHECKPOINT AND THE STATUS
// ============================================================================

/// A checkpoint whose save fails puts no directory of its own in place, so
/// its status and the stats name the sequence the directory in place holds.
/// A file where the save stages its directory fails the save once the
/// journal is synced. With the file gone, the checkpoint commits and names
/// the sequence its directory holds.
#[test]
fn a_checkpoint_whose_save_fails_names_the_sequence_the_directory_holds() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("unsaved-status.zdb");
    let (collection, _faults) = faulty(&path, Durability::PerCall);
    add(&collection, 0..2);
    let staging = temp.at("unsaved-status.zdb.zdbtmp");
    std::fs::write(&staging, b"a file where the staging directory goes").unwrap();
    match collection.checkpoint() {
        Err(Error::RemoveTreeFailed { .. }) => {}
        other => panic!("expected the save to fail at its staging directory, got {other:?}"),
    }
    assert_eq!(manifest(&path)["journal"]["sequence"], json!(0));
    assert_eq!(manifest(&path)["identity"]["sequence"], json!(0));
    let status = collection.journal_status().unwrap();
    assert_eq!(
        status.checkpoint_sequence, 0,
        "the status names the sequence the directory in place holds"
    );
    assert_eq!(status.sequence_reached, 3, "two records and a commit");
    assert_eq!(status.records_since_checkpoint(), 2);
    assert_eq!(
        collection
            .stats()
            .get("journal_sequence")
            .map(String::as_str),
        Some("0"),
        "the stats name the sequence the directory in place holds"
    );
    std::fs::remove_file(&staging).unwrap();
    collection.checkpoint().unwrap();
    assert_eq!(collection.journal_status().unwrap().checkpoint_sequence, 3);
    assert_eq!(manifest(&path)["journal"]["sequence"], json!(3));
}

/// `checkpoint` is a save into the journal's own directory, and needs one.
/// The status reports the journal's directory, its policy, the sequence the
/// checkpoint holds, the last sequence handed to the journal, the operation
/// records a replay would apply, the bytes of every segment and the segments.
#[test]
fn checkpoint_writes_to_the_journals_own_directory_and_needs_one() {
    let plain = Collection::build(declaration(), None);
    match plain.checkpoint() {
        Err(Error::NotJournaled) => {}
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(plain.journal_status(), None);

    let temp = TempDir::new("durability-tests");
    let path = temp.at("checkpoint.zdb");
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    let journal = journal_path(&path).unwrap();
    let header = SEGMENT_HEADER_BYTES as u64;

    let status = collection.journal_status().unwrap();
    assert_eq!(status.path, journal);
    assert_eq!(status.durability, Durability::PerCall);
    assert_eq!(status.checkpoint_sequence, 0);
    assert_eq!(status.sequence_reached, 0);
    assert_eq!(status.records_since_checkpoint(), 0);
    assert_eq!(status.bytes, Some(header));
    assert_eq!(status.segments, 1);

    add(&collection, 0..6);
    let status = collection.journal_status().unwrap();
    assert_eq!(status.records_since_checkpoint(), 6);
    assert_eq!(status.sequence_reached, 7, "six records and a commit");
    assert!(status.bytes.unwrap() > header);
    assert_eq!(status.bytes, Some(Segments::of(&path).total_bytes()));

    collection.checkpoint().unwrap();
    assert_eq!(collection.journal_sequence(), 7);
    let status = collection.journal_status().unwrap();
    assert_eq!(status.checkpoint_sequence, 7);
    assert_eq!(status.sequence_reached, 7);
    assert_eq!(status.records_since_checkpoint(), 0);
    assert_eq!(
        status.bytes,
        Some(header),
        "the checkpoint rolled onto an empty segment"
    );
    assert_eq!(status.segments, 1);
    let stats = collection.stats();
    assert_eq!(stats.get("journal_segments").map(String::as_str), Some("1"));
    assert_eq!(
        stats.get("journal_bytes").map(String::as_str),
        Some(header.to_string().as_str())
    );
    assert_eq!(manifest(&path)["journal"]["sequence"], json!(7));

    let interval = Collection::build(declaration(), None);
    interval
        .journal_to(
            temp.at("interval.zdb").to_str().unwrap(),
            Durability::PerInterval(Duration::from_millis(25)),
        )
        .unwrap();
    assert_eq!(
        interval.journal_status().unwrap().durability,
        Durability::PerInterval(Duration::from_millis(25))
    );
    drop(collection);
    let (recovered, report) = recover(&path, Durability::PerCall);
    assert_eq!(report.replayed, 0);
    assert_eq!(recovered.len(), 6);
}

// ============================================================================
// AN EXTERNAL TOKENIZER
// ============================================================================

/// A tokenizer of the caller's own: bars separate terms, case is kept.
#[derive(Debug)]
struct Bars;

impl Tokenizer for Bars {
    fn tokenize(&self, text: &str, term: &mut dyn FnMut(&str)) -> Result<(), Error> {
        text.split('|').filter(|t| !t.is_empty()).for_each(term);
        Ok(())
    }
}

fn hits(collection: &Collection, text: &str) -> Vec<String> {
    collection
        .search_text(text, None, 5, IdfScope::Corpus)
        .unwrap()
        .into_iter()
        .map(|hit| hit.0)
        .collect()
}

/// A text layer declared with an external tokenizer recovers only when the
/// tokenizer is handed to `recover`, as it is to `load_with`, and the
/// records that live in the journal alone are found through it.
#[test]
fn a_recovery_takes_the_tokenizer_the_text_layer_was_declared_with() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("bars.zdb");
    let declaration = declaration()
        .with_text("text", SparseConfig::default(), Arc::new(Bars))
        .unwrap();
    let collection = Collection::build(declaration, None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();

    // Past the checkpoint, so the records and their terms live in the
    // journal alone.
    let text_record = |id: &str, dense: [f32; 2], text: &str| ParsedRecord {
        id: id.to_string(),
        vector: dense.to_vec(),
        sparse: Some(SparseHalf::Terms(collection.tokenize(text).unwrap())),
        metadata: HashMap::new(),
    };
    let added = collection.add_records(
        vec![
            text_record("a", [1.0, 0.0], "Alpha|beta"),
            text_record("b", [0.0, 1.0], "beta|GAMMA"),
        ],
        vec![],
        false,
    );
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    assert_eq!(hits(&collection, "GAMMA"), ["b"]);
    drop(collection);

    match Collection::recover(path.to_str().unwrap(), None, Durability::PerCall) {
        Err(Error::TokenizerRequired { space }) => assert_eq!(space, "text"),
        other => panic!(
            "expected the tokenizer to be required, got {:?}",
            other.map(|_| "a collection")
        ),
    }
    let (recovered, report) = Collection::recover(
        path.to_str().unwrap(),
        Some(Arc::new(Bars)),
        Durability::PerCall,
    )
    .unwrap();
    assert_eq!(report.replayed, 5, "two inserts and three interned terms");
    assert_eq!(hits(&recovered, "GAMMA"), ["b"]);
    assert_eq!(hits(&recovered, "Alpha"), ["a"]);
    assert_eq!(
        hits(&recovered, "alpha"),
        Vec::<String>::new(),
        "the queries run through the caller's tokenizer, which keeps case"
    );
    assert_eq!(hits(&recovered, "gamma delta"), Vec::<String>::new());

    // And the recovered collection keeps taking text through it.
    let added = recovered.add_records(
        vec![ParsedRecord {
            id: "c".to_string(),
            vector: vec![1.0, 1.0],
            sparse: Some(SparseHalf::Terms(
                recovered.tokenize("GAMMA|delta").unwrap(),
            )),
            metadata: HashMap::new(),
        }],
        vec![],
        false,
    );
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    let mut gamma = hits(&recovered, "GAMMA");
    gamma.sort();
    assert_eq!(gamma, ["b", "c"]);
}

/// A term whose record the journal refused is not interned, so the next
/// term takes its id and a replay meets the ids the live dictionary issued.
#[test]
fn a_term_whose_record_was_refused_is_not_interned() {
    let temp = TempDir::new("durability-tests");
    let path = temp.at("terms.zdb");
    let declaration = declaration()
        .with_text("text", SparseConfig::default(), Arc::new(Bars))
        .unwrap();
    let collection = Collection::build(declaration, None);
    let storage = FaultyStorage::at(&path);
    let faults = storage.faults.clone();
    collection.attach_sink(Box::new(sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    )));
    collection.save(path.to_str().unwrap()).unwrap();
    let text_record = |id: &str, text: &str| ParsedRecord {
        id: id.to_string(),
        vector: vec![1.0, 0.0],
        sparse: Some(SparseHalf::Terms(collection.tokenize(text).unwrap())),
        metadata: HashMap::new(),
    };

    // The write of the first term's record fails, and is cut back.
    faults.writes.arm(0, 1);
    let refused = collection.add_records(vec![text_record("a", "lost|kept")], vec![], false);
    assert_eq!(refused.total_errors, 1);
    assert_eq!(
        collection.term_count(),
        Some(0),
        "no term of the refused record is held"
    );
    let added = collection.add_records(vec![text_record("b", "kept|other")], vec![], false);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    assert_eq!(collection.term_count(), Some(2));
    drop(collection);

    let (recovered, report) = Collection::recover(
        path.to_str().unwrap(),
        Some(Arc::new(Bars)),
        Durability::PerCall,
    )
    .unwrap();
    assert_eq!(report.replayed, 3, "one insert and two interned terms");
    assert_eq!(hits(&recovered, "kept"), ["b"]);
    assert_eq!(recovered.term_count(), Some(2));
}

// ============================================================================
// AN OVERWRITE AND A TRAINING WHOSE COMMIT FAILS
// ============================================================================

/// A journal sink that fails the sync of the first commit to follow a record
/// of `kind` once it is armed, by arming the storage's fault just before
/// that commit, so the writer withdraws the call as it withdraws any whose
/// sync fails.
#[derive(Debug)]
struct FailsAfter {
    inner: crate::JournalSink,
    faults: Arc<Faults>,
    kind: zeusdb_vector_core::OperationKind,
    armed: Arc<std::sync::atomic::AtomicBool>,
    pending: bool,
}

impl crate::OperationSink for FailsAfter {
    fn append(
        &mut self,
        kind: zeusdb_vector_core::OperationKind,
        payload: &[u8],
    ) -> Result<(), Error> {
        self.pending |= kind == self.kind;
        self.inner.append(kind, payload)
    }
    fn commit(&mut self) -> Result<(), Error> {
        let pending = std::mem::take(&mut self.pending);
        if pending && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst) {
            self.faults.syncs.arm(0, 1);
        }
        self.inner.commit()
    }
    fn sync(&mut self) -> Result<(), Error> {
        self.inner.sync()
    }
    fn sequence_reached(&self) -> u64 {
        self.inner.sequence_reached()
    }
    fn roll(&mut self, base: zeusdb_vector_core::SegmentBase) -> Result<(), Error> {
        self.inner.roll(base)
    }
    fn journal_file(&self) -> Option<&str> {
        self.inner.journal_file()
    }
    fn journal_collection_id(&self) -> Option<u128> {
        self.inner.journal_collection_id()
    }
    fn journal_path(&self) -> Option<&Path> {
        crate::OperationSink::journal_path(&self.inner)
    }
    fn durability(&self) -> Option<Durability> {
        crate::OperationSink::durability(&self.inner)
    }
}

/// A collection declared by `declaration`, journaled at `path` through a
/// sink that fails the first commit after a record of `kind` once the flag
/// it returns is set, with the empty checkpoint written.
fn failing_after(
    path: &Path,
    declaration: Declaration,
    quantization: Option<super::QuantizationConfig>,
    kind: zeusdb_vector_core::OperationKind,
) -> (Collection, Arc<std::sync::atomic::AtomicBool>) {
    let collection = Collection::build(declaration, quantization);
    let storage = FaultyStorage::at(path);
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sink = FailsAfter {
        inner: sink_over(
            &storage,
            path,
            collection.collection_id(),
            Durability::PerCall,
        ),
        faults: storage.faults.clone(),
        kind,
        armed: armed.clone(),
        pending: false,
    };
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    (collection, armed)
}

/// The record `i` as an overwrite replaces it, with another vector.
fn replacement(i: usize) -> ParsedRecord {
    ParsedRecord {
        vector: vec![-1.0 - i as f32, 7.0],
        ..record(i)
    }
}

fn vector_of(collection: &Collection, id: &str) -> Vec<f32> {
    collection
        .records(vec![id.to_string()], true, false)
        .unwrap()[0]
        .vector
        .clone()
        .unwrap()
}

/// An overwrite whose commit fails keeps every record it would
/// replace, live and after a crash, since its removal and its inserts are
/// one call and the removal runs only once that call commits.
#[test]
fn an_overwrite_whose_commit_fails_keeps_what_it_replaces() {
    let tmp = TempDir::new("overwrite-fault");
    let path = tmp.at("index.zdb");
    let (collection, armed) = failing_after(
        &path,
        declaration(),
        None,
        zeusdb_vector_core::OperationKind::Insert,
    );
    add(&collection, 0..4);
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let replaced = collection.add_records(vec![replacement(0), replacement(1)], vec![], true);
    assert_eq!(replaced.total_errors, 2, "{:?}", replaced.errors);
    assert_eq!(ids(&collection), ["r0", "r1", "r2", "r3"]);
    assert_eq!(vector_of(&collection, "r0"), record(0).vector);
    assert_eq!(vector_of(&collection, "r1"), record(1).vector);

    let crashed = copy_journaled(&path, "overwrite-fault-crashed.zdb");
    let (recovered, _) = recover(&crashed, Durability::PerCall);
    assert_eq!(ids(&recovered), ["r0", "r1", "r2", "r3"]);
    assert_eq!(vector_of(&recovered, "r0"), record(0).vector);
    assert_eq!(vector_of(&recovered, "r1"), record(1).vector);
}

/// A journal sink that copies the directory and the journal aside at the
/// first insert handed over once it is armed, which is the state a process
/// killed at that moment leaves.
#[derive(Debug)]
struct CopiesAtTheInsert {
    inner: crate::JournalSink,
    directory: std::path::PathBuf,
    armed: Arc<std::sync::atomic::AtomicBool>,
}

impl crate::OperationSink for CopiesAtTheInsert {
    fn append(
        &mut self,
        kind: zeusdb_vector_core::OperationKind,
        payload: &[u8],
    ) -> Result<(), Error> {
        if kind == zeusdb_vector_core::OperationKind::Insert
            && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            copy_journaled(&self.directory, "overwrite-crash-copy.zdb");
        }
        self.inner.append(kind, payload)
    }
    fn commit(&mut self) -> Result<(), Error> {
        self.inner.commit()
    }
    fn sync(&mut self) -> Result<(), Error> {
        self.inner.sync()
    }
    fn sequence_reached(&self) -> u64 {
        self.inner.sequence_reached()
    }
    fn roll(&mut self, base: zeusdb_vector_core::SegmentBase) -> Result<(), Error> {
        self.inner.roll(base)
    }
    fn journal_file(&self) -> Option<&str> {
        self.inner.journal_file()
    }
    fn journal_collection_id(&self) -> Option<u128> {
        self.inner.journal_collection_id()
    }
    fn journal_path(&self) -> Option<&Path> {
        crate::OperationSink::journal_path(&self.inner)
    }
    fn durability(&self) -> Option<Durability> {
        crate::OperationSink::durability(&self.inner)
    }
}

/// A crash inside an overwrite, once its removal has reached the
/// journal and before its inserts have, recovers every record it would
/// replace, since nothing of the call is committed until its inserts are.
#[test]
fn a_crash_inside_an_overwrite_keeps_what_it_replaces() {
    let tmp = TempDir::new("overwrite-crash");
    let path = tmp.at("index.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FaultyStorage::at(&path);
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sink = CopiesAtTheInsert {
        inner: sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        ),
        directory: path.clone(),
        armed: armed.clone(),
    };
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 0..4);
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let replaced = collection.add_records(vec![replacement(0), replacement(1)], vec![], true);
    assert_eq!(replaced.total_errors, 0, "{:?}", replaced.errors);
    drop(collection);

    let copy = tmp.at("overwrite-crash-copy.zdb");
    let (recovered, _) = recover(&copy, Durability::PerCall);
    assert_eq!(ids(&recovered), ["r0", "r1", "r2", "r3"]);
    assert_eq!(vector_of(&recovered, "r0"), record(0).vector);
    assert_eq!(vector_of(&recovered, "r1"), record(1).vector);
}

/// A declaration with product quantization that trains at 1,000 records,
/// the least a declaration takes.
fn trained_declaration() -> (Declaration, super::QuantizationConfig) {
    let declaration = Declaration::validate(2, "l2", 4, 50, 2000, vec![]).unwrap();
    let quantization = declaration
        .quantization(1, 2, 1000, None, super::StorageMode::QuantizedWithRaw)
        .unwrap();
    (declaration, quantization)
}

/// The codebook a trained collection holds, as the bits of every value.
fn codebook_of(collection: &Collection) -> Vec<u32> {
    collection
        .dense()
        .pq
        .as_ref()
        .unwrap()
        .with_centroids(|centroids| {
            centroids
                .iter()
                .flatten()
                .flatten()
                .map(|value| value.to_bits())
                .collect()
        })
}

/// A training whose record fails to commit trains nothing, live
/// or after a crash: what was fitted is dropped and the live collection
/// stays untrained with its set full, and a replay of the records trains
/// nothing at the insert that filled the set and passes over the withdrawn
/// record. The first call after the checkpoint trains, and a replay of its
/// record installs the codebook it fitted.
#[test]
fn a_training_whose_record_fails_trains_nothing_live_or_replayed() {
    let tmp = TempDir::new("training-fault");
    let path = tmp.at("index.zdb");
    let (declaration, quantization) = trained_declaration();
    let (collection, armed) = failing_after(
        &path,
        declaration,
        Some(quantization),
        zeusdb_vector_core::OperationKind::Train,
    );
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let added = try_add(&collection, 0..1000);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    assert!(
        added.errors.iter().any(|e| e.contains("Training failed")),
        "{:?}",
        added.errors
    );
    assert_eq!(collection.len(), 1000);
    assert!(!collection.can_use_quantization(), "nothing trained live");
    assert!(collection.is_training_ready());

    let crashed = copy_journaled(&path, "training-fault-crashed.zdb");
    let (recovered, _) = recover(&crashed, Durability::PerCall);
    assert_eq!(recovered.len(), 1000);
    assert!(
        !recovered.can_use_quantization(),
        "nothing trained on the replay either"
    );
    assert!(recovered.is_training_ready());
    drop(recovered);

    collection.checkpoint().unwrap();
    add(&collection, 1000..1001);
    assert!(collection.can_use_quantization(), "the next call trains");
    let crashed = copy_journaled(&path, "training-crashed.zdb");
    let (recovered, _) = recover(&crashed, Durability::PerCall);
    assert!(recovered.can_use_quantization());
    assert_eq!(codebook_of(&recovered), codebook_of(&collection));
    assert_eq!(
        recovered.training_completed_at(),
        collection.training_completed_at()
    );
    assert_eq!(ids(&recovered), ids(&collection));
}

/// An add whose training's record fails to commit inserts its records and
/// counts no error, and the training's entry in `errors` says the training's
/// record was withdrawn, since the call's own records committed before it.
/// Every later change is refused until a checkpoint commits.
#[test]
fn a_failed_training_names_the_trainings_record_and_counts_no_record() {
    let tmp = TempDir::new("training-entry");
    let path = tmp.at("index.zdb");
    let (declaration, quantization) = trained_declaration();
    let (collection, armed) = failing_after(
        &path,
        declaration,
        Some(quantization),
        zeusdb_vector_core::OperationKind::Train,
    );
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let added = try_add(&collection, 0..1000);
    assert_eq!(added.inserted.len(), 1000);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    let entry = added
        .errors
        .iter()
        .find(|e| e.starts_with("Training failed: "))
        .expect("the training's entry");
    assert!(
        entry.contains(
            "The training's record was withdrawn by an abort record, so the training does not \
             come back after a crash."
        ),
        "{entry}"
    );
    assert!(!entry.contains("The call's records"), "{entry}");
    armed.store(false, std::sync::atomic::Ordering::SeqCst);
    let next = try_add(&collection, 1000..1001);
    assert_eq!(next.total_errors, 1, "{:?}", next.errors);
    assert!(
        next.errors[0].contains("Call checkpoint()"),
        "{:?}",
        next.errors
    );
}
