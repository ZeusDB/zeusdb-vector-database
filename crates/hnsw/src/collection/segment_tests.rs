//! The sink over a journal of segments.
//!
//! A segment rolls at a commit once it passes the roll length, which the
//! tests set low through the override debug builds carry, so a journal of
//! several segments is reached with a few records. A write that fails part
//! way is cut back, and one whose cut fails too stops the sink until a
//! checkpoint, as a failed seal of a full segment does. A sink in a process
//! other than the one that opened it refuses everything.

#![allow(clippy::disallowed_types)]

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use serde_json::json;
use zeusdb_vector_core::{
    set_segment_roll_bytes, Error, FsStorage, InsertParts, Operation,
    JOURNAL_RECORD_OVERHEAD_BYTES, SEGMENT_HEADER_BYTES,
};

use super::journal_support::{
    copy_journaled, expected_of, quarantine_of, set_aside, sink_over, FaultyStorage, Segments,
    TempDir, SYNC_LIMIT,
};
use super::{Collection, Declaration, OperationSink, ParsedRecord};
use crate::journal::{Durability, JournalPolicy};

fn declaration() -> Declaration {
    Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap()
}

fn record(i: usize) -> ParsedRecord {
    ParsedRecord {
        id: format!("r{i}"),
        vector: vec![i as f32 * 0.5, 1.0],
        sparse: None,
        metadata: HashMap::from([("i".to_string(), json!(i))]),
    }
}

fn add(collection: &Collection, range: std::ops::Range<usize>) {
    let records: Vec<ParsedRecord> = range.map(record).collect();
    let added = collection.add_records(records, vec![], false);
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

fn recover(path: &Path) -> (Collection, crate::Recovery) {
    Collection::recover(path.to_str().unwrap(), None, Durability::PerCall).unwrap()
}

/// A journaled collection whose segments roll at `bytes`.
fn rolling(path: &Path, bytes: u64, durability: Durability) -> Collection {
    set_segment_roll_bytes(bytes);
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(path.to_str().unwrap(), durability)
        .unwrap();
    set_segment_roll_bytes(0);
    collection
}

/// Records spread over segments read back as one journal, the stats count
/// every segment and every byte, a checkpoint rolls past all of them onto
/// one, and a load opens a journal of several segments and appends to the
/// last.
#[test]
fn a_journal_of_several_segments_reads_back_as_one() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("rolled.zdb");
    let collection = rolling(&path, 300, Durability::PerCall);
    for i in 0..12 {
        add(&collection, i..i + 1);
    }
    let segments = Segments::of(&path);
    assert!(segments.numbers.len() >= 4, "{:?}", segments.numbers);
    let status = collection.journal_status().unwrap();
    assert_eq!(status.segments, segments.numbers.len());
    assert_eq!(status.bytes, Some(segments.total_bytes()));
    assert_eq!(status.records_since_checkpoint(), 12);
    let stats = collection.stats();
    assert_eq!(
        stats.get("journal_segments"),
        Some(&segments.numbers.len().to_string())
    );
    let before = ids(&collection);
    drop(collection);

    let (recovered, report) = recover(&path);
    assert_eq!(report.replayed, 12);
    assert_eq!(report.segments, segments.numbers.len());
    assert_eq!(ids(&recovered), before);
    add(&recovered, 12..13);
    assert_eq!(
        Segments::of(&path).numbers.len(),
        segments.numbers.len(),
        "a reopened writer appends to the last segment"
    );
    recovered.checkpoint().unwrap();
    let after = Segments::of(&path);
    assert_eq!(
        after.numbers.len(),
        1,
        "the checkpoint rolled past every segment"
    );
    assert_eq!(after.total_bytes(), SEGMENT_HEADER_BYTES as u64);
    assert_eq!(
        zeusdb_vector_core::read_segment_header(&after.bytes[0], "s")
            .unwrap()
            .base,
        expected_of(&path).base
    );
}

/// The interval policy's thread follows the active segment through every
/// roll, so what it syncs is the segment records land in, and a recovery
/// holds every record the calls returned from. After each add the thread's
/// next sync is of the segment active once the add returned. Where the add
/// rolled the journal that is the new segment, since the roll sealed the
/// full one with a sync of its own.
#[test]
fn the_interval_thread_follows_the_active_segment() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("interval.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FaultyStorage::at(&path);
    let faults = storage.faults.clone();
    set_segment_roll_bytes(300);
    let sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerInterval(Duration::from_millis(2)),
    );
    set_segment_roll_bytes(0);
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    let syncs = &faults.thread_syncs;
    for i in 0..10 {
        let from = syncs.begun();
        add(&collection, i..i + 1);
        let active = *Segments::of(&path).numbers.iter().max().unwrap();
        let synced = syncs.wait_ended(from).unwrap_or_else(|| {
            panic!("the thread made no sync within {SYNC_LIMIT:?} of add {i}, so it hung")
        });
        assert_eq!(
            synced, active,
            "after add {i} the thread synced segment {synced} while segment {active} is active"
        );
    }
    assert!(
        Segments::of(&path).numbers.len() > 2,
        "the adds rolled the journal"
    );
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path);
    assert_eq!(report.replayed, 10);
    assert_eq!(ids(&recovered), before);
}

/// A write that fails part way is cut back, so the record after it in the
/// same call follows the last whole one and is acknowledged with the call,
/// and a crash afterwards recovers it. One more call before the crash is
/// recovered too, where a write that was not cut back would have turned the
/// journal into one no load opens.
#[test]
fn a_write_that_fails_part_way_is_cut_back_and_what_follows_survives() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("cut.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FaultyStorage::at(&path);
    let faults = storage.faults.clone();
    collection.attach_sink(Box::new(sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    )));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 0..3);

    // r3's write lands half its bytes and fails; r4 follows in the call.
    faults.writes.arm(0, 1);
    let added = collection.add_records(vec![record(3), record(4)], vec![], false);
    assert_eq!(added.total_errors, 1, "{:?}", added.errors);
    assert!(
        added.errors[0].starts_with("Vector r3:"),
        "{}",
        added.errors[0]
    );
    assert!(
        added.errors[0].contains("were cut back"),
        "{}",
        added.errors[0]
    );
    assert!(collection.contains("r4"));
    let after_r4 = copy_journaled(&path, "after-r4.zdb");
    add(&collection, 5..6);
    let after_r5 = copy_journaled(&path, "after-r5.zdb");

    let (recovered, report) = recover(&after_r4);
    assert_eq!(report.damage, None, "nothing of r3 is left");
    assert_eq!(ids(&recovered), ["r0", "r1", "r2", "r4"]);
    let (recovered, _) = recover(&after_r5);
    assert_eq!(ids(&recovered), ["r0", "r1", "r2", "r4", "r5"]);
    assert_eq!(ids(&recovered), ids(&collection));
}

/// A write that fails part way and whose cut back fails too leaves the
/// sink taking nothing more, so every record after it is refused, until a
/// checkpoint rolls the journal onto a new segment.
#[test]
fn a_failed_cut_stops_the_sink_until_a_checkpoint() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("stuck.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FaultyStorage::at(&path);
    let faults = storage.faults.clone();
    collection.attach_sink(Box::new(sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    )));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 0..2);

    faults.writes.arm(0, 1);
    faults.cuts.arm(0, 1);
    let added = collection.add_records(vec![record(2), record(3)], vec![], false);
    assert_eq!(added.total_errors, 2, "{:?}", added.errors);
    assert!(
        added.errors[0].contains("could not be cut back"),
        "{}",
        added.errors[0]
    );
    assert!(
        added.errors[1].ends_with("so the journal takes nothing more until checkpoint() succeeds."),
        "{}",
        added.errors[1]
    );
    match collection.remove_points(&["r0".to_string()]) {
        Err(Error::JournalIoFailed { error, .. }) => {
            assert!(
                error.ends_with("so the journal takes nothing more until checkpoint() succeeds."),
                "{error}"
            )
        }
        other => panic!("expected the refusal, got {other:?}"),
    }
    collection.checkpoint().unwrap();
    add(&collection, 4..6);
    let before = ids(&collection);
    drop(collection);
    let (recovered, report) = recover(&path);
    assert_eq!(report.replayed, 2);
    assert_eq!(ids(&recovered), before);
}

/// The bytes a call of one record adds to a segment, being its insert and
/// its commit. Every record from `record(1)` to `record(9)` encodes to the
/// same length.
fn call_bytes() -> u64 {
    let probe = record(1);
    let mut payload = Vec::new();
    Operation::encode_insert(
        &InsertParts {
            id: &probe.id,
            vector: &probe.vector,
            metadata: &probe.metadata,
            sparse: None,
        },
        &mut payload,
    );
    (payload.len() + 8 + 2 * JOURNAL_RECORD_OVERHEAD_BYTES) as u64
}

/// A failed sync of the full segment, which a roll makes before it starts
/// the next one, stops the sink until a checkpoint commits, since a later
/// sync does not show that the records it covered reached the device. The
/// call whose commit rolled returns with its records committed, and every
/// call after it is refused until a checkpoint commits. The segment rolls at
/// the third call, whose seal is its second sync under the per-call policy
/// and its first under the policy that never syncs.
#[test]
fn a_failed_seal_stops_the_sink_until_a_checkpoint() {
    for (durability, before_the_seal) in [(Durability::PerCall, 1), (Durability::NoSync, 0)] {
        let temp = TempDir::new("segment-tests");
        let path = temp.at("sealed.zdb");
        let collection = Collection::build(declaration(), None);
        let storage = FaultyStorage::at(&path);
        let faults = storage.faults.clone();
        set_segment_roll_bytes(SEGMENT_HEADER_BYTES as u64 + 2 * call_bytes() + 1);
        let sink = sink_over(&storage, &path, collection.collection_id(), durability);
        set_segment_roll_bytes(0);
        collection.attach_sink(Box::new(sink));
        collection.save(path.to_str().unwrap()).unwrap();
        add(&collection, 1..2);
        add(&collection, 2..3);
        faults.syncs.arm(before_the_seal, 1);
        add(&collection, 3..4);
        assert!(
            faults.syncs.spent(),
            "{durability:?}: the seal's sync failed"
        );
        assert_eq!(
            Segments::of(&path).numbers.len(),
            1,
            "{durability:?}: the failed seal started no segment"
        );
        let refused = collection.add_records(vec![record(4)], vec![], false);
        assert_eq!(
            refused.total_errors, 1,
            "{durability:?}: the call after a failed seal is refused: {:?}",
            refused.errors
        );
        collection.checkpoint().unwrap();
        add(&collection, 5..6);
        let before = ids(&collection);
        assert_eq!(before, ["r1", "r2", "r3", "r5"]);
        drop(collection);
        let (recovered, _) = recover(&path);
        assert_eq!(ids(&recovered), before);
    }
}

/// A sink in a process other than the one that opened it, which is what a
/// child forked from it is, refuses every append, commit, sync and roll
/// with `JournalForked` and writes nothing. In its own process the same
/// sink takes its checkpoint and its records.
#[test]
fn a_forked_sink_refuses_everything() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("forked.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FsStorage::at(&path).unwrap();
    let mut sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    );
    sink.pretend_forked();
    let forked = |result: Result<(), Error>| {
        assert!(
            matches!(result, Err(Error::JournalForked { .. })),
            "{result:?}"
        )
    };
    forked(sink.append(zeusdb_vector_core::OperationKind::Clear, &[]));
    forked(sink.commit());
    forked(sink.sync());
    forked(sink.roll(zeusdb_vector_core::SegmentBase::default()));
    assert!(
        Segments::of(&path).numbers.is_empty(),
        "nothing was written"
    );

    sink.pretend_own_process();
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 0..2);
    drop(collection);
    let (recovered, report) = recover(&path);
    assert_eq!(report.replayed, 2);
    assert_eq!(recovered.len(), 2);
}

/// A child forked while the fault a failed commit left stands refuses every
/// mutation with `JournalForked`, since the checkpoint the fault's refusal
/// asks for is one the child cannot take.
#[test]
fn a_forked_sink_refuses_with_the_fork_while_a_fault_stands() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("forked-fault.zdb");
    let collection = Collection::build(declaration(), None);
    let storage = FsStorage::at(&path).unwrap();
    let mut sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    );
    sink.pretend_forked();
    collection.attach_sink(Box::new(sink));
    collection.fault_sink("the device refused the sync");
    let added = collection.add_records(vec![record(0)], vec![], false);
    assert_eq!(added.total_errors, 1, "{:?}", added.errors);
    assert!(
        added.errors[0].contains("a child forked from it"),
        "{:?}",
        added.errors
    );
    let cleared = collection.clear();
    assert!(
        matches!(cleared, Err(Error::JournalForked { .. })),
        "{cleared:?}"
    );
    let checkpointed = collection.checkpoint();
    assert!(
        matches!(checkpointed, Err(Error::JournalForked { .. })),
        "{checkpointed:?}"
    );
}

/// A load whose resume cannot write over the empty segment a refused
/// checkpoint left, for a reason other than a refusal of writes, opens with
/// every record and that segment counted, and the journal takes nothing
/// until the roll of a checkpoint writes it. The records a checkpoint lets in
/// after it come back at the next load.
#[test]
fn a_load_whose_resume_cannot_write_the_empty_segment_opens_with_it_counted() {
    let temp = TempDir::new("segment-tests");
    let path = temp.at("namesake.zdb");
    let storage = FaultyStorage::at(&path);
    let collection = Collection::build(declaration(), None);
    add(&collection, 0..4);
    let sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    );
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 4..8);
    collection.checkpoint().unwrap();
    storage.faults.opens.arm(0, 1);
    assert!(
        collection.checkpoint().is_err(),
        "the checkpoint whose roll cannot write the empty segment is refused"
    );
    drop(collection);

    storage.faults.opens.arm(0, 1);
    let (loaded, _) = crate::persistence::load_from(
        &storage,
        path.to_str().unwrap(),
        None,
        crate::journal::JournalPolicy::Replay(Durability::PerCall),
    )
    .unwrap_or_else(|error| panic!("the load is refused: {error}"));
    assert_eq!(ids(&loaded).len(), 8);
    assert_eq!(loaded.journal_status().unwrap().segments, 1);
    let refused = loaded.add_records(vec![record(8)], vec![], false);
    assert_eq!(refused.total_errors, 1);
    assert!(
        refused.errors[0].contains("could not give way to the checkpoint's"),
        "{:?}",
        refused.errors
    );
    loaded.checkpoint().unwrap();
    add(&loaded, 8..10);
    drop(loaded);
    let (recovered, _) = recover(&path);
    assert_eq!(ids(&recovered).len(), 10);
}

/// A checkpoint whose segment another program removed starts the next one and
/// goes on, whether the segment held no record, so that the next one takes
/// its name, or held records, which the checkpoint holds. The journal then
/// counts its one segment, and the records it takes come back at the next
/// load. On Windows no other program can remove the segment that takes the
/// records, which the journal holds open until the next one is created, so
/// the first case runs on the other systems.
#[test]
fn a_checkpoint_goes_on_where_another_program_removed_its_segment() {
    let cases: &[usize] = if cfg!(windows) { &[2] } else { &[0, 2] };
    for &appended in cases {
        let temp = TempDir::new("segment-tests");
        let path = temp.at("gone.zdb");
        let storage = FaultyStorage::at(&path);
        let collection = Collection::build(declaration(), None);
        let sink = sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        );
        collection.attach_sink(Box::new(sink));
        collection.save(path.to_str().unwrap()).unwrap();
        add(&collection, 0..4);
        collection.checkpoint().unwrap();
        if appended > 0 {
            add(&collection, 4..4 + appended);
        }
        storage.faults.gone.arm(0, 1);
        collection
            .checkpoint()
            .unwrap_or_else(|error| panic!("{appended} appended: {error}"));
        assert!(
            storage.faults.gone.spent(),
            "{appended} appended: the segment went before the roll reached it"
        );
        assert_eq!(
            collection.journal_status().unwrap().segments,
            1,
            "{appended} appended"
        );
        add(&collection, 6..9);
        let before = ids(&collection);
        drop(collection);
        let (recovered, report) = recover(&path);
        assert_eq!(report.replayed, 3, "{appended} appended");
        assert_eq!(ids(&recovered), before, "{appended} appended");
    }
}

/// A checkpoint with nothing recorded since the last one, and a load that
/// finds a segment whose creation a crash interrupted, each write a header
/// over the file that stands. Neither asks for a removal or a creation, so a
/// storage that refuses both stops neither, and the journal holds that
/// segment at every step.
#[test]
fn a_segment_with_no_record_is_written_over_and_not_created_again() {
    for by_a_load in [false, true] {
        let temp = TempDir::new("segment-tests");
        let path = temp.at("written.zdb");
        let dir = path.to_str().unwrap();
        let storage = FaultyStorage::at(&path);
        let collection = Collection::build(declaration(), None);
        let sink = sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        );
        collection.attach_sink(Box::new(sink));
        collection.save(dir).unwrap();
        add(&collection, 0..4);
        collection.checkpoint().unwrap();
        storage.faults.creates.arm(0, 1);
        storage.faults.removes.arm(0, 1);
        let collection = if by_a_load {
            drop(collection);
            let segments = Segments::of(&path);
            std::fs::write(&segments.files[0], &segments.bytes[0][..60]).unwrap();
            let policy = JournalPolicy::Replay(Durability::PerCall);
            crate::persistence::load_from(&storage, dir, None, policy)
                .unwrap()
                .0
        } else {
            collection.checkpoint().unwrap();
            collection
        };
        assert!(!storage.faults.creates.spent() && !storage.faults.removes.spent());
        add(&collection, 4..6);
        drop(collection);
        let segments = Segments::of(&path);
        assert_eq!(segments.numbers, vec![6], "by a load {by_a_load}");
        assert!(segments.read(&expected_of(&path)).unwrap().active.is_some());
        let (recovered, report) = recover(&path);
        assert_eq!(report.replayed, 2);
        assert_eq!(ids(&recovered).len(), 6);
    }
}

/// A load whose resume cannot open the active segment for writing, for a
/// reason other than a refusal of writes, opens with every record and that
/// segment counted, and the journal takes nothing until the roll of a
/// checkpoint moves past it. The records a checkpoint lets in after it come
/// back at the next load. The active segment holds no record in one case
/// and records in the other.
#[test]
fn a_load_whose_resume_cannot_open_the_active_segment_opens_with_it_counted() {
    for appended in [0usize, 2] {
        let temp = TempDir::new("segment-tests");
        let path = temp.at("shared.zdb");
        let storage = FaultyStorage::at(&path);
        let collection = Collection::build(declaration(), None);
        add(&collection, 0..4);
        let sink = sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        );
        collection.attach_sink(Box::new(sink));
        collection.save(path.to_str().unwrap()).unwrap();
        add(&collection, 4..8);
        collection.checkpoint().unwrap();
        add(&collection, 8..8 + appended);
        drop(collection);

        storage.faults.opens.arm(0, 1);
        let (loaded, _) = crate::persistence::load_from(
            &storage,
            path.to_str().unwrap(),
            None,
            crate::journal::JournalPolicy::Replay(Durability::PerCall),
        )
        .unwrap_or_else(|error| panic!("appended {appended}: the load is refused: {error}"));
        assert_eq!(ids(&loaded).len(), 8 + appended);
        assert_eq!(loaded.journal_status().unwrap().segments, 1);
        let refused = loaded.add_records(vec![record(20)], vec![], false);
        assert_eq!(refused.total_errors, 1);
        assert!(
            refused.errors[0].contains("could not be opened for writing"),
            "{:?}",
            refused.errors
        );
        loaded.checkpoint().unwrap();
        add(&loaded, 20..22);
        drop(loaded);
        let (recovered, _) = recover(&path);
        assert_eq!(ids(&recovered).len(), 10 + appended);
    }
}

/// The ids the directory beside the journal `storage` keeps held at the
/// first opening for writing or removal of a segment that `checkpoint` asks
/// for, read alone from a copy taken at `copy` before it, and what
/// `checkpoint` gave.
fn held_at_first_change<T>(
    storage: &FaultyStorage,
    copy: &Path,
    checkpoint: impl FnOnce() -> T,
) -> (Vec<String>, T) {
    *storage.faults.copy_before_change.lock().unwrap() = Some(copy.to_path_buf());
    let outcome = checkpoint();
    assert!(
        storage.faults.copy_before_change.lock().unwrap().is_none(),
        "the checkpoint asks for the opening or the removal of a segment"
    );
    let alone = Collection::load_checkpoint_only(copy.to_str().unwrap(), None).unwrap();
    (ids(&alone), outcome)
}

/// A checkpoint while another handle holds the active segment, letting
/// others read it and nothing more, loses no record, and the first
/// checkpoint after that handle closes holds every record before it writes
/// over or removes any segment. The handle stops the segment's opening for
/// writing and its removal, as it does on Windows. With no record after the
/// last checkpoint, the checkpoint while the handle is held raises, since the
/// segment it rolls onto takes the held one's name, and the journal takes
/// nothing; with records, it lands and keeps the held segment counted. At
/// each checkpoint's first opening or removal of a segment, whether it lands
/// or not, the directory in place, read alone, holds every record the
/// collection holds, and a load while the handle is held reads every record.
/// A held segment with records, which that load finds stale and cannot move,
/// stays whole and counted until the next load moves it into the quarantine.
#[test]
fn a_checkpoint_while_another_handle_holds_the_active_segment_loses_no_record() {
    for appended in [0usize, 2] {
        let temp = TempDir::new("segment-tests");
        let path = temp.at("held.zdb");
        let storage = FaultyStorage::at(&path);
        let collection = Collection::build(declaration(), None);
        add(&collection, 0..4);
        let sink = sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        );
        collection.attach_sink(Box::new(sink));
        collection.save(path.to_str().unwrap()).unwrap();
        add(&collection, 4..8);
        collection.checkpoint().unwrap();
        add(&collection, 8..8 + appended);
        drop(collection);
        let journal = Segments::of(&path);
        let [active] = journal.numbers[..] else {
            panic!(
                "appended {appended}: one segment, got {:?}",
                journal.numbers
            );
        };
        let segment = std::path::PathBuf::from(&journal.files[0]);
        *storage.faults.held.lock().unwrap() = Some(active);
        let load = || {
            crate::persistence::load_from(
                &storage,
                path.to_str().unwrap(),
                None,
                crate::journal::JournalPolicy::Replay(Durability::PerCall),
            )
            .unwrap_or_else(|error| panic!("appended {appended}: the load is refused: {error}"))
            .0
        };

        let loaded = load();
        let mut expected = ids(&loaded);
        assert_eq!(expected.len(), 8 + appended);
        let (held, outcome) =
            held_at_first_change(&storage, &temp.at("at-held.zdb"), || loaded.checkpoint());
        assert_eq!(
            held, expected,
            "appended {appended}: the directory in place holds every record by then"
        );
        assert_eq!(
            std::fs::read(&segment).unwrap(),
            journal.bytes[0],
            "appended {appended}: the held segment is as it was"
        );
        match outcome {
            Err(error) if appended == 0 => {
                assert!(error.to_string().contains("could not give way"), "{error}");
                let refused = loaded.add_records(vec![record(20)], vec![], false);
                assert_eq!(refused.total_errors, 1, "the journal takes nothing");
            }
            Ok(()) if appended > 0 => {
                assert_eq!(loaded.journal_status().unwrap().segments, 2);
                add(&loaded, 20..22);
                expected = ids(&loaded);
            }
            other => panic!("appended {appended}: the checkpoint gave {other:?}"),
        }
        drop(loaded);

        let loaded = load();
        assert_eq!(
            ids(&loaded),
            expected,
            "appended {appended}: a load while the handle is held reads every record"
        );
        *storage.faults.held.lock().unwrap() = None;
        let (closed, outcome) =
            held_at_first_change(&storage, &temp.at("at-closed.zdb"), || loaded.checkpoint());
        outcome.unwrap();
        assert_eq!(
            closed, expected,
            "appended {appended}: the directory in place holds every record by then"
        );
        let stays = appended > 0;
        assert_eq!(
            loaded.journal_status().unwrap().segments,
            1 + usize::from(stays)
        );
        assert_eq!(
            std::fs::read(&segment).unwrap() == journal.bytes[0],
            stays,
            "appended {appended}"
        );
        add(&loaded, 30..32);
        drop(loaded);
        let (recovered, _) = recover(&path);
        assert_eq!(ids(&recovered).len(), expected.len() + 2);
        assert_eq!(Segments::of(&path).numbers.len(), 1);
        let held = if stays {
            set_aside(&journal)
        } else {
            Default::default()
        };
        assert_eq!(quarantine_of(&path), held, "appended {appended}");
    }
}
