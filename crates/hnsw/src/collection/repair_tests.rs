//! What a load asked to repair a damaged journal keeps, sets aside and
//! writes.
//!
//! Each class of damage is built on a journal of six calls in two segments,
//! see `journal_support::damaged_journal`, and held to the repair's rules:
//! every call before the damaged one kept, that call and every byte after
//! it copied whole into one quarantine folder, the journal cut there, a
//! checkpoint taken and the folder's marker removed. A stale segment is
//! instead copied whole into the folder and removed, and nothing is cut. A
//! kill at each of the repair's points, followed by a plain load and a
//! second repair, is the crash matrix's to hold.

use std::io;
use std::path::Path;

use serde_json::{json, Value};
use zeusdb_vector_core::{
    encode_journal_record, encode_segment_header, read_legacy_journal, Error, FsStorage, Operation,
    SegmentBase, SegmentHeader, Storage, JOURNAL_RECORD_HEADER_BYTES,
    JOURNAL_RECORD_OVERHEAD_BYTES, SEGMENT_HEADER_BYTES,
};

use super::journal_support::{
    aside_folder, copy_fixture, damaged_journal, expected_of, files_under, manifest, put_back,
    quarantine_of, FaultyStorage, RefusingStorage, Segments, TempDir, DAMAGED_CALL_RECORDS,
    REPAIR_CLASSES,
};
use super::{Collection, Declaration, ParsedRecord};
use crate::journal::{journal_path, CheckpointTaken, Durability, JournalPolicy, Note};
use crate::Recovery;

const DIM: usize = 4;

fn declaration() -> Declaration {
    Declaration::validate(DIM, "l2", 8, 50, 200, vec![]).unwrap()
}

fn record(i: usize) -> ParsedRecord {
    ParsedRecord {
        id: format!("r{i}"),
        vector: (0..DIM).map(|d| (i * DIM + d) as f32 * 0.25).collect(),
        sparse: None,
        metadata: [("i".to_string(), json!(i))].into_iter().collect(),
    }
}

fn repair(path: &Path) -> Result<(Collection, Recovery), Error> {
    Collection::recover_with(
        path.to_str().unwrap(),
        None,
        JournalPolicy::Repair(Durability::PerCall),
    )
}

fn plain(path: &Path) -> Result<(Collection, Recovery), Error> {
    Collection::recover(path.to_str().unwrap(), None, Durability::PerCall)
}

fn ids(collection: &Collection) -> Vec<String> {
    let mut ids: Vec<String> = collection
        .ids()
        .iter()
        .map(|(_, id)| id.to_string())
        .collect();
    ids.sort();
    ids
}

/// The ids the first `calls` calls of a damaged journal add, sorted.
fn kept_ids(calls: usize) -> Vec<String> {
    let mut ids: Vec<String> = (0..DAMAGED_CALL_RECORDS * calls)
        .map(|i| format!("r{i}"))
        .collect();
    ids.sort();
    ids
}

/// The kind of damage a repair names each class by.
fn kind_of(class: &str) -> &'static str {
    match class {
        "corrupt" | "sealed" => "corrupt",
        "header" => "header",
        _ => "decode",
    }
}

/// The whole operation records the bytes a repair of `class` sets aside
/// hold, as the reader's scans count them. A record whose checksum fails is
/// not whole, and one whose checksum holds is, whether it decodes or not.
fn records_set_aside(class: &str) -> u64 {
    match class {
        // The fifth and sixth calls, one record of them damaged.
        "corrupt" => 5,
        // The second to the sixth calls, one record of them damaged.
        "sealed" => 14,
        // The fifth and sixth calls, behind a header that does not read.
        "header" => 6,
        // The third to the sixth calls.
        _ => 12,
    }
}

/// A journaled directory of `calls` calls of three records each.
fn journaled(path: &Path, calls: usize) {
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    for call in 0..calls {
        let first = DAMAGED_CALL_RECORDS * call;
        let batch = (first..first + DAMAGED_CALL_RECORDS).map(record).collect();
        let added = collection.add_records(batch, vec![], false);
        assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    }
}

/// Each class of damage is cut at the first record of the call it touches:
/// every call before it is kept, that call and every byte after it are set
/// aside whole in one folder whose name ends at the first sequence set
/// aside, holding no marker and a report of the cut, the report and the
/// warning say what was cut and why, and the directory opens plainly from
/// then on. A load that does not repair refuses each class first, and its
/// refusal names `repair=True` with the cut.
#[test]
fn a_repair_keeps_every_call_before_the_damage_for_each_class() {
    for class in REPAIR_CLASSES.into_iter().filter(|class| *class != "stale") {
        let tmp = TempDir::new("repair-class");
        let path = tmp.at("index.zdb");
        let (calls, aside) = damaged_journal(&path, class, declaration(), record);
        let first_discarded = 1 + 4 * calls as u64;

        let refused = plain(&path)
            .err()
            .unwrap_or_else(|| panic!("{class}: a plain load opened a damaged journal"));
        match (class, &refused) {
            ("corrupt" | "sealed", Error::JournalCorrupt { cut_sequence, .. }) => {
                assert_eq!(*cut_sequence, first_discarded, "{class}");
            }
            (
                "header",
                Error::JournalRepairable {
                    refusal,
                    cut_sequence,
                    ..
                },
            ) => {
                assert!(
                    matches!(**refusal, Error::JournalHeaderInvalid { .. }),
                    "{refusal:?}"
                );
                assert_eq!(*cut_sequence, first_discarded, "{class}");
            }
            (
                "decode",
                Error::JournalRepairable {
                    refusal,
                    cut_sequence,
                    ..
                },
            ) => {
                assert!(
                    matches!(**refusal, Error::JournalRecordInvalid { .. }),
                    "{refusal:?}"
                );
                assert_eq!(*cut_sequence, first_discarded, "{class}");
            }
            (class, other) => panic!("{class}: a plain load refused with {other:?}"),
        }
        let message = refused.to_string();
        assert!(message.contains("repair=True"), "{class}: {message}");
        assert!(
            message.contains(&format!("before record {first_discarded}")),
            "{class}: {message}"
        );

        let (repaired, report) = repair(&path).unwrap_or_else(|e| panic!("{class}: {e}"));
        assert_eq!(ids(&repaired), kept_ids(calls), "{class}");
        let cut = report.repair.clone().unwrap();
        assert_eq!(cut.discarded_from, Some(first_discarded), "{class}");
        assert_eq!(cut.kept_through, first_discarded - 1, "{class}");
        assert_eq!(cut.bytes_discarded, aside.len() as u64, "{class}");
        assert_eq!(cut.records_discarded, records_set_aside(class), "{class}");
        let damage = report.damage.clone().unwrap();
        assert_eq!(damage.kind, kind_of(class), "{class}");
        assert!(damage.detail.is_some(), "{class}");
        assert_eq!(
            report.checkpoint_taken,
            Some(CheckpointTaken::Repair),
            "{class}"
        );
        assert_eq!(report.read_only, None, "{class}");

        let (files, folders, unsealed) = quarantine_of(&path);
        assert_eq!(folders.len(), 1, "{class}");
        assert!(!unsealed, "{class}: the repair's marker is gone");
        let folder = &folders[0];
        assert!(
            folder.ends_with(&format!("-{first_discarded}")) && !folder.contains(':'),
            "{class}: {folder}"
        );
        let held: Vec<u8> = files.iter().flat_map(|(_, bytes)| bytes.clone()).collect();
        assert!(
            held == aside,
            "{class}: the quarantine holds {} bytes where the cut took {}",
            held.len(),
            aside.len()
        );
        let quarantine = journal_path(&path).unwrap().join("quarantine").join(folder);
        assert_eq!(cut.quarantine.as_deref(), Some(quarantine.as_path()));
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(quarantine.join("repair.json")).unwrap())
                .unwrap();
        assert_eq!(
            written["cut"]["sequence"],
            json!(first_discarded),
            "{class}"
        );
        assert_eq!(written["kept_through"], json!(first_discarded - 1));
        assert_eq!(
            written["records_discarded"],
            json!(records_set_aside(class))
        );
        assert_eq!(written["bytes_discarded"], json!(aside.len()));
        assert_eq!(written["damage"]["kind"], json!(kind_of(class)));
        assert_eq!(
            written["files"].as_array().unwrap().len(),
            files.len(),
            "{class}: the report names every file"
        );
        let warning = report.repair_warning("index.zdb").unwrap();
        assert!(
            warning.contains(&format!("record {first_discarded}"))
                && warning.contains(&quarantine.display().to_string()),
            "{warning}"
        );
        assert_eq!(report.read_only_warning("index.zdb"), None);

        // The checkpoint sealed the history, so the journal holds the one
        // segment it rolled onto, and every later load is a plain one.
        assert_eq!(
            Segments::of(&path).numbers,
            vec![first_discarded],
            "{class}"
        );
        drop(repaired);
        let (again, again_report) = plain(&path).unwrap_or_else(|e| panic!("{class}: {e}"));
        assert_eq!(ids(&again), kept_ids(calls), "{class}");
        assert_eq!(again_report.damage, None, "{class}");
        drop(again);
        let (third, third_report) = repair(&path).unwrap();
        assert_eq!(third_report.repair, None, "{class}: nothing more to cut");
        assert_eq!(third_report.checkpoint_taken, None, "{class}");
        assert_eq!(ids(&third), kept_ids(calls), "{class}");
    }
}

/// A repair leaves the segment of a later save, which holds no record, where
/// it is until the load ends, whatever the damage before it. It keeps and sets
/// aside what it does without that segment. The warning of the later save
/// names what the repair kept, and comes at the next load as well where a
/// process stopped before that end.
#[test]
fn a_repair_leaves_the_segment_of_a_later_save_until_the_load_ends() {
    for class in REPAIR_CLASSES {
        let tmp = TempDir::new("repair-later");
        let (path, alone) = (tmp.at("index.zdb"), tmp.at("alone.zdb"));
        for at in [&path, &alone] {
            damaged_journal(at, class, declaration(), record);
        }
        let of = expected_of(&path);
        let header = encode_segment_header(&SegmentHeader {
            collection_id: of.collection_id,
            base: SegmentBase {
                snapshot: of.base.snapshot ^ 1,
                sequence: 29,
                generation: of.base.generation + 1,
                parent: of.base.snapshot,
            },
            first_sequence: 30,
        });
        let journal = FsStorage::at(&path).unwrap().journal_dir();
        std::fs::write(journal.segment_path(30), header).unwrap();

        let (without, plain_report) = repair(&alone).unwrap();
        let (repaired, report) = repair(&path).unwrap_or_else(|e| panic!("{class}: {e}"));
        assert_eq!(ids(&repaired), ids(&without), "{class}");
        let (cut, alone_cut) = (report.repair.clone().unwrap(), plain_report.repair.unwrap());
        assert_eq!(cut.kept_through, alone_cut.kept_through, "{class}");
        assert_eq!(cut.discarded_from, alone_cut.discarded_from, "{class}");
        assert_eq!(cut.bytes_discarded, alone_cut.bytes_discarded, "{class}");
        assert_eq!(
            cut.records_discarded, alone_cut.records_discarded,
            "{class}"
        );
        let dir = path.to_str().unwrap();
        assert!(report.repair_warning(dir).is_some(), "{class}");
        let [warning]: [String; 1] = report.journal_warnings(dir).try_into().unwrap();
        let kept = cut.kept_through;
        assert!(
            warning.starts_with(&format!(
                "The directory {dir} holds the changes up to sequence {kept}, and so does the index."
            )) && warning.contains(" a later save, at sequence 29, "),
            "{class}: {warning}"
        );
        drop(repaired);
        assert_eq!(Segments::of(&path).numbers, [kept + 1, 30], "{class}");

        let (again, report) = plain(&path).unwrap_or_else(|e| panic!("{class}: {e}"));
        assert_eq!(ids(&again), ids(&without), "{class}");
        assert_eq!(report.repair, None, "{class}");
        assert_eq!(report.journal_warnings(dir), [warning], "{class}");
        again.end_load().unwrap();
        drop(again);
        assert_eq!(Segments::of(&path).numbers, [kept + 1], "{class}");
        let (_, report) = plain(&path).unwrap();
        assert!(report.notes.is_empty(), "{class}: {:?}", report.notes);
    }
}

/// A repair of a journal with no damage and no repair unfinished is a plain
/// load: the same report but for the repair's part, and no byte of the
/// directory or the journal changes.
#[test]
fn a_repair_of_an_undamaged_journal_changes_nothing() {
    let tmp = TempDir::new("repair-clean");
    let path = tmp.at("index.zdb");
    journaled(&path, 4);
    let journal = journal_path(&path).unwrap();
    let before = files_under(&[&path, &journal]);
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(4));
    drop(repaired);
    assert_eq!(files_under(&[&path, &journal]), before);
    assert_eq!(report.repair, None);
    assert_eq!(report.damage, None);
    assert_eq!(report.checkpoint_taken, None);
    assert_eq!(report.repair_warning("index.zdb"), None);
    let (_, plain_report) = plain(&path).unwrap();
    assert_eq!(report, plain_report);
    assert_eq!(files_under(&[&path, &journal]), before);
}

/// A directory with no journal opens under a repair as it opens without
/// one.
#[test]
fn a_repair_of_a_directory_with_no_journal_is_a_plain_load() {
    let tmp = TempDir::new("repair-none");
    let path = tmp.at("index.zdb");
    let collection = Collection::build(declaration(), None);
    collection.add_records((0..5).map(record).collect(), vec![], false);
    collection.save(path.to_str().unwrap()).unwrap();
    drop(collection);
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(repaired.len(), 5);
    assert!(!report.journaled);
    assert_eq!(report.repair, None);
    assert!(!journal_path(&path).unwrap().exists());
}

/// A journal that is not the directory's is refused under a repair as
/// without one, and nothing is set aside.
#[test]
fn a_repair_refuses_a_journal_that_is_not_the_directorys() {
    let tmp = TempDir::new("repair-other");
    let path = tmp.at("index.zdb");
    let other = tmp.at("other.zdb");
    journaled(&path, 2);
    journaled(&other, 2);
    let journal = journal_path(&path).unwrap();
    for (number, bytes) in Segments::of(&other)
        .numbers
        .iter()
        .zip(Segments::of(&other).bytes)
    {
        std::fs::write(journal.join(format!("{number:020}.zdbseg")), bytes).unwrap();
    }
    let before = files_under(&[&path, &journal]);
    assert!(matches!(
        repair(&path),
        Err(Error::JournalNotThisCollection { .. })
    ));
    assert_eq!(files_under(&[&path, &journal]), before);
    assert!(!journal.join("quarantine").exists());
}

/// A record that decodes and will not apply is found during the replay,
/// after the records of its call before it were applied. The repair reads
/// the checkpoint again and replays the calls before that call, so no part
/// of it is applied, and cuts at its first record.
#[test]
fn a_record_that_will_not_apply_is_cut_with_its_call() {
    let tmp = TempDir::new("repair-apply");
    let path = tmp.at("index.zdb");
    journaled(&path, 6);
    // The fourth call's third record names an internal id other than the
    // one the collection would issue, under a checksum that holds.
    let sequence = 1 + 4 * 3 + 2;
    let segments = Segments::of(&path);
    let contents = segments.read(&expected_of(&path)).unwrap();
    let live = contents
        .records
        .iter()
        .find(|live| live.record.sequence == sequence)
        .unwrap();
    let (internal_id, level) = match Operation::decode(&live.record, DIM, "").unwrap() {
        Operation::Insert {
            internal_id, level, ..
        } => (internal_id, level),
        other => panic!("{other:?}"),
    };
    let mut payload = live.record.payload.to_vec();
    Operation::stamp_insert(&mut payload, internal_id + 7, level);
    let mut out = Vec::new();
    encode_journal_record(sequence, live.record.kind, &payload, &mut out);
    let at = live.record.offset as usize;
    let mut bytes = segments.bytes[0].clone();
    bytes[at..at + out.len()].copy_from_slice(&out);
    std::fs::write(
        journal_path(&path)
            .unwrap()
            .join(format!("{:020}.zdbseg", segments.numbers[0])),
        &bytes,
    )
    .unwrap();

    let refused = plain(&path)
        .err()
        .expect("a plain load refuses a record that will not apply");
    let Error::JournalRepairable {
        refusal,
        cut_sequence,
        ..
    } = &refused
    else {
        panic!("a plain load refused with {refused:?}");
    };
    assert!(
        matches!(**refusal, Error::JournalReplayFailed { .. }),
        "{refusal:?}"
    );
    assert_eq!(
        *cut_sequence,
        1 + 4 * 3,
        "the cut is at the call's first record"
    );
    assert!(refused.to_string().contains("repair=True"), "{refused}");
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(
        ids(&repaired),
        kept_ids(3),
        "none of the fourth call is held"
    );
    assert!(!repaired.contains("r9") && !repaired.contains("r10"));
    let damage = report.damage.clone().unwrap();
    assert_eq!(damage.kind, "apply");
    assert_eq!(damage.sequence, sequence);
    let cut = report.repair.clone().unwrap();
    assert_eq!(cut.discarded_from, Some(1 + 4 * 3));
    assert_eq!(cut.records_discarded, 9);
    assert_eq!(report.replayed, 9, "the calls before the cut, applied once");
    drop(repaired);
    let (again, _) = plain(&path).unwrap();
    assert_eq!(ids(&again), kept_ids(3));
}

/// Where the medium refuses the repair's first write, the kept calls are
/// replayed in memory, nothing on the medium changes, the collection opens
/// read only and refuses every change, and the report and the warning
/// describe the cut the repair would make with no quarantine. A medium that
/// refuses the lock file's write and one that refuses the quarantine's
/// folder are each such a medium.
#[test]
fn a_repair_on_a_medium_that_cannot_be_written_opens_read_only() {
    for denied_at_quarantine in [false, true] {
        let tmp = TempDir::new("repair-read-only");
        let path = tmp.at("index.zdb");
        let (calls, aside) = damaged_journal(&path, "corrupt", declaration(), record);
        let journal = journal_path(&path).unwrap();
        let before = files_under(&[&path, &journal]);
        let loaded = if denied_at_quarantine {
            let storage = FaultyStorage::at(&path);
            storage.faults.quarantines_denied.arm(0, 1);
            crate::persistence::load_from(
                &storage,
                path.to_str().unwrap(),
                None,
                JournalPolicy::Repair(Durability::PerCall),
            )
        } else {
            let storage = RefusingStorage::at(&path, io::ErrorKind::PermissionDenied);
            crate::persistence::load_from(
                &storage,
                path.to_str().unwrap(),
                None,
                JournalPolicy::Repair(Durability::PerCall),
            )
        };
        let (collection, report) = loaded.unwrap();
        assert_eq!(ids(&collection), kept_ids(calls));
        assert!(report.read_only.is_some(), "{report:?}");
        let cut = report.repair.clone().unwrap();
        assert_eq!(cut.quarantine, None);
        assert_eq!(cut.bytes_discarded, aside.len() as u64);
        assert_eq!(report.checkpoint_taken, None);
        let warning = report.repair_warning("index.zdb").unwrap();
        assert!(
            warning.contains("read only") && warning.contains(report.read_only.as_ref().unwrap()),
            "{warning}"
        );
        assert_eq!(report.read_only_warning("index.zdb"), None);
        let added = collection.add_records(vec![record(99)], vec![], false);
        assert_eq!(added.total_errors, 1);
        drop(collection);
        assert_eq!(files_under(&[&path, &journal]), before);
        assert!(!journal.join("quarantine").exists());
    }
}

/// A failure at the repair's first write that is not a medium refusing
/// writes refuses the load, and nothing changes.
#[test]
fn a_failure_at_the_quarantine_refuses_the_load() {
    let tmp = TempDir::new("repair-fails");
    let path = tmp.at("index.zdb");
    damaged_journal(&path, "corrupt", declaration(), record);
    let journal = journal_path(&path).unwrap();
    let before = files_under(&[&path, &journal]);
    let storage = FaultyStorage::at(&path);
    storage.faults.quarantines.arm(0, 1);
    let refused = crate::persistence::load_from(
        &storage,
        path.to_str().unwrap(),
        None,
        JournalPolicy::Repair(Durability::PerCall),
    );
    match refused {
        Err(Error::JournalIoFailed { what, .. }) => assert_eq!(what, "set aside"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("the load went on past a quarantine it could not write"),
    }
    assert_eq!(files_under(&[&path, &journal]), before);
}

/// A repair that finds a journal holding a withdrawn call and a marker
/// left by a repair whose checkpoint never landed under the directory's own
/// snapshot takes one checkpoint for both, reported as the repair's, and
/// removes the marker.
#[test]
fn a_repair_that_meets_an_abort_takes_one_checkpoint() {
    let tmp = TempDir::new("repair-abort");
    let path = tmp.at("index.zdb");
    {
        let collection = Collection::build(declaration(), None);
        let storage = FaultyStorage::at(&path);
        let sink = super::journal_support::sink_over(
            &storage,
            &path,
            collection.collection_id(),
            Durability::PerCall,
        );
        collection.attach_sink(Box::new(sink));
        collection.save(path.to_str().unwrap()).unwrap();
        collection.add_records((0..3).map(record).collect(), vec![], false);
        storage.faults.syncs.arm(0, 1);
        let refused = collection.add_records((3..6).map(record).collect(), vec![], false);
        assert_eq!(refused.total_errors, 3);
    }
    let identity = &manifest(&path)["identity"];
    let folder = journal_path(&path)
        .unwrap()
        .join("quarantine")
        .join("20261021T000000000Z-9");
    std::fs::create_dir_all(&folder).unwrap();
    let report = json!({
        "damage": {"kind": "corrupt", "segment": "x", "at": 0, "sequence": 9, "detail": null},
        "base": {"snapshot": identity["snapshot"], "sequence": identity["sequence"]},
        "cut": {"segment": "x", "at": 0, "sequence": 9},
        "kept_through": 8,
        "records_discarded": 0,
        "bytes_discarded": 0,
        "files": [],
        "repaired_at": "2026-10-21T00:00:00+00:00"
    });
    std::fs::write(folder.join("repair.json"), report.to_string()).unwrap();
    std::fs::write(folder.join("UNSEALED"), b"").unwrap();

    let generation = manifest(&path)["identity"]["generation"].as_u64().unwrap();
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(1));
    assert_eq!(report.checkpoint_taken, Some(CheckpointTaken::Repair));
    assert_eq!(report.repair, None, "nothing was damaged");
    drop(repaired);
    assert!(!folder.join("UNSEALED").exists());
    assert_eq!(
        manifest(&path)["identity"]["generation"].as_u64().unwrap(),
        generation + 1,
        "one checkpoint"
    );
}

/// A repair that stopped after its cut, where the header of the first
/// segment past the checkpoint did not read, leaves a journal that holds no
/// segment. The report beside the marker says that it kept nothing past the
/// checkpoint, so a plain load and a second repair each open the checkpoint
/// and note the repair alone. Where the report says that it kept a call past
/// the checkpoint, and the segment that holds the call is gone, each is
/// refused.
#[test]
fn a_journal_with_no_segment_opens_where_a_repair_set_every_call_aside() {
    for policy in [
        JournalPolicy::Replay(Durability::PerCall),
        JournalPolicy::Repair(Durability::PerCall),
    ] {
        for kept in [false, true] {
            let tmp = TempDir::new("repair-stopped");
            let path = tmp.at("index.zdb");
            let dir = path.to_str().unwrap();
            if kept {
                damaged_journal(&path, "header", declaration(), record);
            } else {
                journaled(&path, 2);
                let segments = Segments::of(&path);
                let mut bytes = segments.bytes[0].clone();
                bytes[40] ^= 0x40;
                std::fs::write(&segments.files[0], &bytes).unwrap();
            }
            let storage = FaultyStorage::at(&path);
            storage.faults.creates.arm(0, 1);
            let stopped = crate::persistence::load_from(
                &storage,
                dir,
                None,
                JournalPolicy::Repair(Durability::PerCall),
            );
            assert!(stopped.is_err(), "the segment after the cut is not created");
            assert!(quarantine_of(&path).2, "the repair's marker stands");
            let left = Segments::of(&path);
            assert_eq!(left.files.is_empty(), !kept);
            for segment in &left.files {
                std::fs::remove_file(segment).unwrap();
            }

            let loaded = Collection::recover_with(dir, None, policy);
            if kept {
                assert!(matches!(loaded, Err(Error::JournalSegmentsMissing { .. })));
            } else {
                let (opened, report) = loaded.unwrap();
                assert!(ids(&opened).is_empty());
                assert!(matches!(report.notes[..], [Note::RepairStopped { .. }]));
            }
        }
    }
}

/// A load after a repair that stopped once its checkpoint had landed opens
/// with every call the repair kept, and says what the repair set aside and in
/// which folder. On a medium that refuses writes no load finishes the repair.
/// On any other a load that repairs finishes it, and the next load says
/// nothing. One that does not says it until another save follows.
#[test]
fn a_load_after_a_repair_that_stopped_names_what_it_set_aside() {
    for repairs in [false, true] {
        let tmp = TempDir::new("repair-stopped");
        let path = tmp.at("index.zdb");
        let dir = path.to_str().unwrap();
        let (calls, _) = damaged_journal(&path, "header", declaration(), record);
        let storage = FaultyStorage::at(&path);
        storage.faults.creates.arm(0, 1);
        let policy = JournalPolicy::Repair(Durability::PerCall);
        let stopped = crate::persistence::load_from(&storage, dir, None, policy);
        assert!(
            stopped.is_err(),
            "the segment after the save is not created"
        );
        let (_, folders, unsealed) = quarantine_of(&path);
        assert!(unsealed, "the repair's marker stands");
        let folder = journal_path(&path)
            .unwrap()
            .join("quarantine")
            .join(&folders[0]);

        let policy = if repairs {
            policy
        } else {
            JournalPolicy::Replay(Durability::PerCall)
        };
        let says = |opened: &Collection, report: &Recovery, finishes: &str| {
            assert_eq!(ids(opened), kept_ids(calls));
            let [warning]: [String; 1] = report.journal_warnings(dir).try_into().unwrap();
            let named = format!("The journal of the directory {dir} was damaged at byte 0 of ");
            assert!(warning.starts_with(&named), "{warning}");
            let ending = format!(
                " was set aside in {} by a repair that stopped before it finished. {finishes}",
                folder.display()
            );
            assert!(warning.ends_with(&ending), "{warning}");
        };
        let refusing = RefusingStorage::at(&path, io::ErrorKind::PermissionDenied);
        let (opened, report) = crate::persistence::load_from(&refusing, dir, None, policy).unwrap();
        assert!(report.read_only.is_some());
        says(
            &opened,
            &report,
            "load(repair=True) finishes that repair once the directory no longer opens read only.",
        );
        assert!(quarantine_of(&path).2);
        drop(opened);

        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        says(
            &opened,
            &report,
            if repairs {
                "This load finished that repair."
            } else {
                "load(repair=True) finishes that repair."
            },
        );
        assert_eq!(quarantine_of(&path).2, !repairs);
        if !repairs {
            opened.checkpoint().unwrap();
        }
        drop(opened);
        let (opened, report) = plain(&path).unwrap();
        assert_eq!(ids(&opened), kept_ids(calls));
        assert!(report.notes.is_empty(), "{:?}", report.notes);
    }
}

/// A journal of format version 1 with a corrupt middle is repaired the same
/// way: every record before the damaged one is kept, since version 1 frames
/// no call, the bytes from it on are set aside in the quarantine of the new
/// journal's directory, the file is cut, and the upgrade's checkpoint seals
/// it. A load that does not repair refuses it, naming `repair=True`.
#[test]
fn a_version_1_journal_is_repaired_into_the_new_journals_quarantine() {
    let tmp = TempDir::new("repair-legacy");
    let path = copy_fixture("v3.0.0-journaled", &tmp.0);
    let storage = FsStorage::at(&path).unwrap();
    let wal = storage.legacy_journal_path().to_path_buf();
    let mut bytes = std::fs::read(&wal).unwrap();
    let checkpoint = manifest(&path)["journal"]["sequence"].as_u64().unwrap();
    let (damaged, at) = {
        let contents = read_legacy_journal(&bytes, "w").unwrap();
        let above: Vec<_> = contents
            .records
            .iter()
            .filter(|record| record.sequence > checkpoint)
            .collect();
        assert!(
            above.len() >= 3,
            "the fixture's journal holds records to cut"
        );
        let damaged = above[above.len() / 2];
        (damaged.sequence, damaged.offset as usize)
    };
    bytes[at + JOURNAL_RECORD_HEADER_BYTES + 1] ^= 0x40;
    std::fs::write(&wal, &bytes).unwrap();

    // What the records before the damaged one build, applied by hand onto
    // the checkpoint.
    let expected = {
        let copy = tmp.at("expected.zdb");
        super::journal_support::copy_tree(&path, &copy);
        let (built, _) =
            Collection::recover_with(copy.to_str().unwrap(), None, JournalPolicy::CheckpointOnly)
                .unwrap();
        let contents = read_legacy_journal(&bytes, "w").unwrap();
        for record in contents
            .records
            .iter()
            .filter(|record| record.sequence > checkpoint && record.sequence < damaged)
        {
            let operation = Operation::decode_legacy(record, built.dim(), "w").unwrap();
            built.apply_legacy(operation).unwrap();
        }
        ids(&built)
    };

    let refused = plain(&path).err().unwrap();
    assert!(refused.to_string().contains("repair=True"), "{refused}");
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), expected);
    assert_eq!(report.upgraded_from.as_deref(), Some("3.0.0"));
    assert_eq!(report.checkpoint_taken, Some(CheckpointTaken::Repair));
    let cut = report.repair.clone().unwrap();
    assert_eq!(cut.discarded_from, Some(damaged));
    assert_eq!(cut.bytes_discarded, (bytes.len() - at) as u64);
    assert_eq!(report.damage.as_ref().unwrap().kind, "corrupt");
    drop(repaired);
    assert_eq!(manifest(&path)["format_version"], json!("5.0.0"));
    assert!(!wal.exists(), "the file goes once the upgrade commits");
    let (files, folders, unsealed) = quarantine_of(&path);
    assert_eq!(folders.len(), 1);
    assert!(!unsealed);
    assert_eq!(files.len(), 1);
    let wal_name = wal.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!(files[0].0, format!("{wal_name}.{at}"));
    assert!(files[0].1 == bytes[at..]);
    let (again, _) = plain(&path).unwrap();
    assert_eq!(ids(&again), expected);
}

/// A segment named at or below the checkpoint's sequence is stale by its
/// name, whatever its header holds. Where its header does not read, a plain
/// load refuses the journal and names `repair=True`, and a repair copies the
/// segment whole into the quarantine and removes it, cuts nothing, and keeps
/// every record of the live segment beside it.
#[test]
fn a_stale_segment_whose_header_does_not_read_is_set_aside_alone() {
    let tmp = TempDir::new("repair-stale");
    let path = tmp.at("index.zdb");
    let (calls, aside) = damaged_journal(&path, "stale", declaration(), record);
    let refused = plain(&path)
        .err()
        .expect("a plain load refuses the stale segment");

    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(calls), "every live call is kept");
    let set_aside = report.repair.clone().unwrap();
    assert_eq!(
        set_aside.discarded_from, None,
        "nothing past the checkpoint"
    );
    assert_eq!(set_aside.records_discarded, 0);
    assert_eq!(set_aside.bytes_discarded, aside.len() as u64);
    assert_eq!(set_aside.kept_through, 4 * calls as u64);
    let damage = report.damage.clone().unwrap();
    assert_eq!((damage.kind, damage.sequence, damage.at), ("header", 1, 0));
    assert_eq!(report.checkpoint_taken, Some(CheckpointTaken::Repair));
    let (files, folders, unsealed) = quarantine_of(&path);
    assert_eq!(folders.len(), 1);
    assert!(!unsealed, "the repair's marker is gone");
    assert!(folders[0].ends_with("-1"), "{}", folders[0]);
    assert_eq!(files.len(), 1, "the stale segment alone is set aside");
    assert_eq!(files[0].0, format!("{:020}.zdbseg", 1));
    assert!(
        files[0].1 == aside,
        "the quarantine holds the segment whole"
    );
    drop(repaired);

    let (again, again_report) = plain(&path).unwrap();
    assert_eq!(ids(&again), kept_ids(calls));
    assert_eq!(again_report.damage, None);
    let message = refused.to_string();
    assert!(
        matches!(refused, Error::JournalHeaderInvalid { .. }) && message.contains("repair=True"),
        "{message}"
    );
}

/// Add a call to the journaled directory at `path`, whose journal holds one
/// segment with no record, and damage the call's first record.
fn damage_a_new_call(path: &Path) {
    let (collection, _) = plain(path).unwrap();
    let added = collection.add_records(vec![record(100)], vec![], false);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    drop(collection);
    let mut segments = Segments::of(path);
    assert_eq!(segments.numbers.len(), 1);
    segments.bytes[0][SEGMENT_HEADER_BYTES + JOURNAL_RECORD_HEADER_BYTES] ^= 1;
    put_back(path, &segments);
    assert!(plain(path).is_err(), "a plain load refuses the damage");
}

/// A journaled directory at `path` of two calls and a checkpoint, with the
/// segment that the checkpoint deletes, which is given back.
fn checkpointed(path: &Path) -> Segments {
    journaled(path, 2);
    let old = Segments::of(path);
    plain(path).unwrap().0.checkpoint().unwrap();
    old
}

/// The files of the folder `folder` of the quarantine beside `path`.
fn files_of(path: &Path, folder: &str) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let quarantine = journal_path(path).unwrap().join("quarantine");
    files_under(&[&quarantine.join(folder)])
}

/// A repair of a journal that also holds the segments of another save copies
/// the damaged part into a folder of its own and moves those segments into
/// another. The report of the repair counts the damaged part alone, no marker
/// stays, and the next load opens with what the repair kept.
#[test]
fn a_repair_sets_aside_the_segments_of_another_save() {
    let tmp = TempDir::new("repair-aside");
    let path = tmp.at("index.zdb");
    let old = checkpointed(&path);
    damage_a_new_call(&path);
    let damaged = Segments::of(&path).bytes[0].len() - SEGMENT_HEADER_BYTES;
    put_back(&path, &old);
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(2));
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(report.repair.unwrap().bytes_discarded, damaged as u64);
    let (_, folders, unsealed) = quarantine_of(&path);
    assert!(!unsealed && folders.len() == 2, "{folders:?}");
    let aside = aside_folder(&old);
    assert!(folders.contains(&aside), "{folders:?}");
    let [(file, bytes)] = &files_of(&path, &aside)[..] else {
        panic!("the folder holds the one segment")
    };
    assert!(file.ends_with(format!("{:020}.zdbseg", old.numbers[0])));
    assert_eq!(*bytes, old.bytes[0]);
    drop(repaired);
    let (again, report) = plain(&path).unwrap();
    assert_eq!(ids(&again), kept_ids(2));
    assert!(report.notes.is_empty(), "{:?}", report.notes);
}

/// A folder that holds segments set aside is not taken for a repair, finished
/// or not. A load, a repair with nothing to set aside and a repair of damage
/// each leave it as it is.
#[test]
fn a_repair_leaves_a_folder_of_segments_set_aside_as_it_is() {
    let tmp = TempDir::new("repair-aside");
    let path = tmp.at("index.zdb");
    let old = checkpointed(&path);
    put_back(&path, &old);
    drop(plain(&path).unwrap());
    let aside = aside_folder(&old);
    let held = files_of(&path, &aside);
    assert_eq!(held.len(), 1);
    for open in [plain, repair] {
        let (opened, report) = open(&path).unwrap();
        assert_eq!(ids(&opened), kept_ids(2));
        assert!(report.notes.is_empty() && report.repair.is_none());
        opened.checkpoint().unwrap();
        drop(opened);
        assert_eq!(files_of(&path, &aside), held);
        assert_eq!(quarantine_of(&path).1, std::slice::from_ref(&aside));
    }
    damage_a_new_call(&path);
    let (repaired, _) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(2));
    assert_eq!(files_of(&path, &aside), held);
}

/// A collection a repair load opened holds its directory exclusive for its
/// life, as one a plain load replayed does, whether its journal was damaged
/// or not. A second repair, a plain load and the checkpoint alone are each
/// refused while it is open, and the directory opens again once it is
/// dropped.
#[test]
fn a_repaired_collection_holds_its_directory_exclusive() {
    let exclusive = if cfg!(windows) {
        "does not let a second handle read"
    } else {
        "mode exclusive"
    };
    for damaged in [true, false] {
        let tmp = TempDir::new("repair-lock");
        let path = tmp.at("index.zdb");
        let calls = if damaged {
            damaged_journal(&path, "corrupt", declaration(), record).0
        } else {
            journaled(&path, 2);
            2
        };
        let (repaired, _) = repair(&path).unwrap();
        let attempts = [
            ("a second repair", repair(&path).map(|_| ())),
            ("a plain load", plain(&path).map(|_| ())),
            (
                "the checkpoint alone",
                Collection::load_checkpoint_only(path.to_str().unwrap(), None).map(|_| ()),
            ),
        ];
        for (what, attempt) in attempts {
            match attempt {
                Err(Error::CollectionLocked { holder, .. }) => {
                    assert!(holder.contains(exclusive), "{what}: {holder}");
                }
                Err(other) => panic!("damaged {damaged}, {what}: refused with {other}"),
                Ok(()) => panic!("damaged {damaged}, {what}: opened beside the repair"),
            }
        }
        drop(repaired);
        let (again, _) = repair(&path).unwrap();
        assert_eq!(ids(&again), kept_ids(calls), "damaged {damaged}");
    }
}

/// A journaled directory whose fourth call holds records with a sparse half,
/// committed by a live collection whose install of that call panicked, so
/// its journal holds the four calls and the collection stopped. The three
/// calls before it hold records with no sparse half. Returns the sequence of
/// the fourth call's first record.
fn journaled_with_a_panicked_call(path: &Path) -> u64 {
    use super::SparseHalf;
    use zeusdb_vector_core::{panic_arm, PanicPoint, SparseVector};
    let declaration = Declaration::validate(DIM, "l2", 8, 50, 200, vec![])
        .unwrap()
        .with_sparse("terms", zeusdb_vector_sparse::SparseConfig::default())
        .unwrap();
    let collection = Collection::build(declaration, None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    for call in 0..3 {
        let first = DAMAGED_CALL_RECORDS * call;
        let batch = (first..first + DAMAGED_CALL_RECORDS).map(record).collect();
        let added = collection
            .run("add()", || {
                Ok::<_, Error>(collection.add_records(batch, vec![], false))
            })
            .unwrap();
        assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    }
    let first = DAMAGED_CALL_RECORDS * 3;
    let batch: Vec<ParsedRecord> = (first..first + DAMAGED_CALL_RECORDS)
        .map(|i| {
            let mut record = record(i);
            record.sparse = Some(SparseHalf::Vector(SparseVector {
                dims: vec![1 + i as u32],
                values: vec![1.0],
            }));
            record
        })
        .collect();
    panic_arm(PanicPoint::InstallBeforeSparse);
    let stopped = collection.run("add()", || {
        Ok::<_, Error>(collection.add_records(batch, vec![], false))
    });
    assert!(
        matches!(stopped, Err(Error::Panicked { stopped: true, .. })),
        "the install of the fourth call panicked and stopped the collection: {stopped:?}"
    );
    drop(collection);
    1 + 4 * 3
}

/// A committed call whose install panics where the replay applies it is a
/// record that will not apply. A plain load refuses it, naming the record,
/// the panic and the cut at the call's first record, and opens nothing. A
/// repair reads the checkpoint again, replays every call before that call,
/// cuts at the call's first record and sets that call aside, and the
/// directory opens plainly from then on.
#[test]
fn a_call_whose_install_panics_at_the_replay_is_cut_with_its_call() {
    use super::run_without_index;
    use zeusdb_vector_core::{panic_arm, PanicPoint};
    let tmp = TempDir::new("repair-panic");
    let path = tmp.at("index.zdb");
    let first = journaled_with_a_panicked_call(&path);
    let cause = "a panic injected at install:before_sparse";

    panic_arm(PanicPoint::InstallBeforeSparse);
    match run_without_index("load()", || plain(&path)) {
        Err(Error::JournalRepairable {
            refusal,
            cut_sequence,
            ..
        }) => {
            let Error::JournalReplayFailed {
                sequence, detail, ..
            } = refusal.as_ref()
            else {
                panic!("a plain load refused with {refusal:?}");
            };
            assert_eq!(
                *sequence, first,
                "the refusal names the record that panicked"
            );
            assert!(detail.contains(cause), "{detail}");
            assert_eq!(cut_sequence, first, "the cut is at the call's first record");
        }
        Err(other) => panic!("a plain load refused with {other:?}"),
        Ok(_) => panic!("a plain load opened the directory"),
    }

    panic_arm(PanicPoint::InstallBeforeSparse);
    let (repaired, report) = match run_without_index("load()", || repair(&path)) {
        Ok(opened) => opened,
        Err(other) => panic!("a repair refused with {other:?}"),
    };
    assert_eq!(
        ids(&repaired),
        kept_ids(3),
        "none of the fourth call is held"
    );
    let damage = report.damage.clone().unwrap();
    assert_eq!(damage.kind, "apply");
    assert_eq!(damage.sequence, first);
    assert!(damage.detail.as_deref().unwrap_or("").contains(cause));
    let cut = report.repair.clone().unwrap();
    assert_eq!(cut.discarded_from, Some(first));
    assert_eq!(cut.kept_through, first - 1);
    assert_eq!(cut.records_discarded, DAMAGED_CALL_RECORDS as u64);
    assert_eq!(report.replayed, 9, "the calls before the cut, applied once");
    assert_eq!(report.checkpoint_taken, Some(CheckpointTaken::Repair));
    let (_, folders, unsealed) = quarantine_of(&path);
    assert_eq!(folders.len(), 1);
    assert!(folders[0].ends_with(&format!("-{first}")), "{}", folders[0]);
    assert!(!unsealed, "the repair's marker is gone");
    let warning = report.repair_warning("index.zdb").unwrap();
    assert!(warning.contains(&format!("record {first}")), "{warning}");
    drop(repaired);

    let (again, again_report) = plain(&path).unwrap();
    assert_eq!(ids(&again), kept_ids(3));
    assert_eq!(again_report.damage, None);
    drop(again);
    let checkpoint = Collection::load_checkpoint_only(path.to_str().unwrap(), None).unwrap();
    assert_eq!(
        ids(&checkpoint),
        kept_ids(3),
        "the repair's checkpoint holds the kept calls"
    );
}

/// A committed record whose install panics where the upgrade replays a
/// journal of format version 1 is a record that will not apply. A plain load
/// refuses it, naming the record, the panic and the cut at the record, and
/// leaves the directory as it was. A repair keeps every record before it,
/// since version 1 frames no call, sets the bytes from it on aside in the
/// quarantine of the new journal's directory, and the upgrade's checkpoint
/// seals the repair.
#[test]
fn a_version_1_record_whose_install_panics_at_the_upgrade_is_cut() {
    use super::run_without_index;
    use zeusdb_vector_core::{panic_arm, PanicPoint};
    let tmp = TempDir::new("repair-legacy-panic");
    let path = copy_fixture("v4.0.0-journaled-text", &tmp.0);
    let storage = FsStorage::at(&path).unwrap();
    let wal = storage.legacy_journal_path().to_path_buf();
    let bytes = std::fs::read(&wal).unwrap();
    let checkpoint = manifest(&path)["journal"]["sequence"].as_u64().unwrap();
    let cause = "a panic injected at install:before_sparse";

    // The records before the first insert that carries a sparse half, which
    // is where the armed point fires, applied by hand onto the checkpoint.
    let copy = tmp.at("expected.zdb");
    super::journal_support::copy_tree(&path, &copy);
    let (built, _) =
        Collection::recover_with(copy.to_str().unwrap(), None, JournalPolicy::CheckpointOnly)
            .unwrap();
    let contents = read_legacy_journal(&bytes, "w").unwrap();
    let mut damaged = None;
    for record in contents
        .records
        .iter()
        .filter(|record| record.sequence > checkpoint)
    {
        let operation = Operation::decode_legacy(record, built.dim(), "w").unwrap();
        if matches!(
            operation,
            Operation::Insert {
                sparse: Some(_),
                ..
            }
        ) {
            damaged = Some((record.sequence, record.offset as usize));
            break;
        }
        built.apply_legacy(operation).unwrap();
    }
    let (damaged, at) = damaged.expect("the fixture's journal holds an insert with terms");
    let expected = ids(&built);
    drop(built);

    panic_arm(PanicPoint::InstallBeforeSparse);
    match run_without_index("load()", || plain(&path)) {
        Err(Error::JournalRepairable {
            refusal,
            cut_sequence,
            cut_at,
            ..
        }) => {
            let Error::JournalReplayFailed {
                sequence, detail, ..
            } = refusal.as_ref()
            else {
                panic!("a plain load refused with {refusal:?}");
            };
            assert_eq!(
                *sequence, damaged,
                "the refusal names the record that panicked"
            );
            assert!(detail.contains(cause), "{detail}");
            assert_eq!(
                (cut_sequence, cut_at),
                (damaged, at as u64),
                "the cut is at the record"
            );
        }
        Err(other) => panic!("a plain load refused with {other:?}"),
        Ok(_) => panic!("a plain load opened the directory"),
    }
    assert_eq!(
        manifest(&path)["format_version"],
        json!("4.0.0"),
        "a refused load leaves the directory as it was"
    );
    assert!(wal.exists());

    panic_arm(PanicPoint::InstallBeforeSparse);
    let (repaired, report) = match run_without_index("load()", || repair(&path)) {
        Ok(opened) => opened,
        Err(other) => panic!("a repair refused with {other:?}"),
    };
    assert_eq!(ids(&repaired), expected);
    assert_eq!(report.upgraded_from.as_deref(), Some("4.0.0"));
    assert_eq!(report.checkpoint_taken, Some(CheckpointTaken::Repair));
    let damage = report.damage.clone().unwrap();
    assert_eq!(damage.kind, "apply");
    assert_eq!(damage.sequence, damaged);
    assert!(damage.detail.as_deref().unwrap_or("").contains(cause));
    let cut = report.repair.clone().unwrap();
    assert_eq!(cut.discarded_from, Some(damaged));
    assert_eq!(cut.bytes_discarded, (bytes.len() - at) as u64);
    drop(repaired);
    assert_eq!(manifest(&path)["format_version"], json!("5.0.0"));
    assert!(!wal.exists(), "the file goes once the upgrade commits");
    let (_, folders, unsealed) = quarantine_of(&path);
    assert_eq!(folders.len(), 1);
    assert!(!unsealed, "the repair's marker is gone");
    let (again, again_report) = plain(&path).unwrap();
    assert_eq!(ids(&again), expected);
    assert_eq!(again_report.damage, None);
}

/// A repair names a record that will not apply in that record's own words,
/// being what refused it, in its report, its warning and the quarantine's
/// `repair.json`, without the words of a plain load's refusal around them.
#[test]
fn a_repair_names_a_record_that_will_not_apply_in_its_own_words() {
    let tmp = TempDir::new("repair-apply-words");
    let path = tmp.at("index.zdb");
    journaled(&path, 6);
    // The fourth call's third record names an internal id seven above the
    // one the collection would issue, under a checksum that holds.
    let sequence = 1 + 4 * 3 + 2;
    let segments = Segments::of(&path);
    let contents = segments.read(&expected_of(&path)).unwrap();
    let live = contents
        .records
        .iter()
        .find(|live| live.record.sequence == sequence)
        .unwrap();
    let (internal_id, level) = match Operation::decode(&live.record, DIM, "").unwrap() {
        Operation::Insert {
            internal_id, level, ..
        } => (internal_id, level),
        other => panic!("{other:?}"),
    };
    let mut payload = live.record.payload.to_vec();
    Operation::stamp_insert(&mut payload, internal_id + 7, level);
    let mut out = Vec::new();
    encode_journal_record(sequence, live.record.kind, &payload, &mut out);
    let at = live.record.offset as usize;
    let mut bytes = segments.bytes[0].clone();
    bytes[at..at + out.len()].copy_from_slice(&out);
    std::fs::write(
        journal_path(&path)
            .unwrap()
            .join(format!("{:020}.zdbseg", segments.numbers[0])),
        &bytes,
    )
    .unwrap();

    let words = format!(
        "The journal and the checkpoint do not belong together: the record names internal id \
         {} and the collection would issue {}.",
        internal_id + 7,
        internal_id
    );
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(
        report.damage.as_ref().unwrap().detail.as_deref(),
        Some(words.as_str())
    );
    let warning = report.repair_warning("index.zdb").unwrap();
    assert!(
        warning.contains(&format!("(apply, at record {sequence}: {words})")),
        "{warning}"
    );
    drop(repaired);
    let (_, folders, _) = quarantine_of(&path);
    let folder = journal_path(&path)
        .unwrap()
        .join("quarantine")
        .join(&folders[0]);
    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(folder.join("repair.json")).unwrap())
            .unwrap();
    assert_eq!(written["damage"]["detail"], json!(words));
}

/// Where a segment between two others is gone, a repair keeps the records of
/// the segments before it and sets aside the ones after it. The refusal of a
/// plain load names the last record that the repair keeps, and the repair, its
/// warning and its report on the disk name that record, the ones that no file
/// holds and the ones that were set aside.
#[test]
fn a_repair_over_a_missing_segment_names_the_records_it_kept() {
    let tmp = TempDir::new("repair-gap");
    let path = tmp.at("index.zdb");
    zeusdb_vector_core::set_segment_roll_bytes(256);
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    zeusdb_vector_core::set_segment_roll_bytes(0);
    for i in 0..6 {
        let added = collection.add_records(vec![record(i)], vec![], false);
        assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    }
    drop(collection);
    let segments = Segments::of(&path);
    let numbers = segments.numbers.clone();
    assert!(numbers.len() >= 4, "{numbers:?}");
    std::fs::remove_file(&segments.files[1]).unwrap();
    // Each call is a record and its commit, so the calls through a sequence
    // are half as many.
    let (kept, cut, end) = (numbers[1] - 1, numbers[2], 12);
    assert!(cut > numbers[1]);

    let refusal = plain(&path)
        .err()
        .expect("a plain load refuses a gap in the run of segments");
    let words = format!(
        " Restore the journal from a copy, or load the directory with repair=True, which keeps \
         every record through {kept}, cuts the journal at byte 0 of the file holding record \
         {cut}, and sets aside record {cut} and every record after it in the journal's \
         quarantine folder."
    );
    assert!(refusal.to_string().ends_with(&words), "{refusal}");

    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(repaired.len() as u64, kept / 2);
    let made = report.repair.clone().unwrap();
    assert_eq!((made.kept_through, made.discarded_from), (kept, Some(cut)));
    assert_eq!(made.records_discarded, (end - cut).div_ceil(2));
    let folder = made.quarantine.clone().unwrap();
    let warning = report.repair_warning("index.zdb").unwrap();
    let words = format!(
        " Every journal record through {kept} was kept. No file of the journal holds the records \
         from {} through {}. Every one from record {cut} on, {} bytes with {} whole changes, was \
         set aside in {}. The journal was cut there and a checkpoint written.",
        kept + 1,
        cut - 1,
        made.bytes_discarded,
        made.records_discarded,
        folder.display()
    );
    assert!(warning.ends_with(&words), "{warning}");
    let written: Value =
        serde_json::from_str(&std::fs::read_to_string(folder.join("repair.json")).unwrap())
            .unwrap();
    assert_eq!(written["kept_through"], json!(kept));
    assert_eq!(written["cut"]["sequence"], json!(cut));

    // The journal goes on after the last record that the repair kept.
    assert_eq!(Segments::of(&path).numbers, [kept + 1]);
    let held = ids(&repaired);
    drop(repaired);
    let (again, report) = plain(&path).unwrap();
    assert_eq!(ids(&again), held);
    assert!(report.notes.is_empty(), "{:?}", report.notes);
}

/// A break of the run of segments, being a first segment whose last call
/// lost its commit, is refused by a plain load naming `repair=True` and the
/// record a repair cuts at, which is that call's first, and the repair keeps
/// every call before it.
#[test]
fn a_plain_load_names_the_repair_for_a_break_of_the_run_of_segments() {
    let tmp = TempDir::new("repair-structure");
    let path = tmp.at("index.zdb");
    let _ = damaged_journal(&path, "corrupt", declaration(), record);
    let segments = Segments::of(&path);
    let first = journal_path(&path)
        .unwrap()
        .join(format!("{:020}.zdbseg", segments.numbers[0]));
    let bytes = std::fs::read(&first).unwrap();
    let commit = JOURNAL_RECORD_OVERHEAD_BYTES + 8;
    std::fs::write(&first, &bytes[..bytes.len() - commit]).unwrap();

    let refused = plain(&path)
        .err()
        .expect("a plain load refuses a broken run of segments");
    let Error::JournalRepairable {
        refusal,
        cut_sequence,
        ..
    } = &refused
    else {
        panic!("a plain load refused with {refused:?}");
    };
    assert!(
        matches!(**refusal, Error::JournalSegmentsInvalid { .. }),
        "{refusal:?}"
    );
    let first_of_fourth = 1 + 4 * 3;
    assert_eq!(*cut_sequence, first_of_fourth);
    let message = refused.to_string();
    assert!(
        message.contains("repair=True")
            && message.contains(&format!("before record {first_of_fourth}")),
        "{message}"
    );
    let (repaired, report) = repair(&path).unwrap();
    assert_eq!(ids(&repaired), kept_ids(3));
    assert_eq!(report.damage.unwrap().kind, "structure");
}
