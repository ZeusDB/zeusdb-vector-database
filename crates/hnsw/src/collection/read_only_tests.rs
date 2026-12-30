//! A load from a medium this process cannot write.
//!
//! A load decides at its first write, before it has changed anything, and a
//! refusal the system gives for a medium that cannot be written or for a
//! missing permission makes a load of a journaled directory read only. The
//! medium is a storage whose every write meets that refusal, under both of
//! the kinds a system gives, and on Linux the real permissions as well.

#![allow(clippy::disallowed_types)]

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use zeusdb_vector_core::{
    Dir, Error, FsStorage, JournalDir, LockFailure, LockMode, Locked, Staged, Storage,
};

use super::journal_support::{
    copy_fixture, copy_tree, date_manifest, files_under, fixture_expected, holds_fixture, manifest,
    put_back, quarantine_of, rewrite_manifest, set_aside, with_a_torn_namesake, FaultyStorage,
    RefusingStorage, Segments, TempDir, FIXTURES,
};
use super::{Collection, Declaration, ParsedRecord};
use crate::journal::{journal_path, Durability, JournalPolicy, Note};

const KINDS: [io::ErrorKind; 2] = [
    io::ErrorKind::ReadOnlyFilesystem,
    io::ErrorKind::PermissionDenied,
];

fn load_through(
    storage: &dyn Storage,
    path: &Path,
    policy: JournalPolicy,
) -> Result<(Collection, crate::Recovery), Error> {
    crate::persistence::load_from(storage, path.to_str().unwrap(), None, policy)
}

fn replay() -> JournalPolicy {
    JournalPolicy::Replay(Durability::PerCall)
}

fn record(i: usize, dim: usize) -> ParsedRecord {
    ParsedRecord {
        id: format!("new{i}"),
        vector: vec![0.5; dim],
        sparse: None,
        metadata: HashMap::new(),
    }
}

/// Every change a collection read only refuses, each with
/// `CollectionReadOnly`.
fn refuses_every_change(collection: &Collection, own: &Path, elsewhere: &Path, dim: usize) {
    let read_only = |result: Result<(), Error>, what: &str| match result {
        Err(Error::CollectionReadOnly { directory, .. }) => {
            assert_eq!(directory, own.to_str().unwrap(), "{what}")
        }
        other => panic!("{what}: expected the refusal, got {other:?}"),
    };
    let added = collection.add_records(vec![record(0, dim), record(1, dim)], vec![], false);
    assert_eq!(added.total_errors, 2);
    assert!(
        added.errors.iter().all(|e| e.contains("cannot write")),
        "{:?}",
        added.errors
    );
    let overwritten = collection.add_records(vec![record(0, dim)], vec![], true);
    assert_eq!(overwritten.total_errors, 1);
    let held = collection
        .ids()
        .iter()
        .next()
        .map(|(_, id)| id.to_string())
        .unwrap();
    read_only(
        collection
            .remove_points(std::slice::from_ref(&held))
            .map(|_| ()),
        "remove",
    );
    read_only(
        collection
            .update_metadata(&held, HashMap::from([("x".to_string(), json!(1))]))
            .map(|_| ()),
        "update",
    );
    read_only(collection.clear().map(|_| ()), "clear");
    read_only(collection.compact().map(|_| ()), "compact");
    read_only(
        collection
            .add_metadata(HashMap::from([("k".to_string(), "v".to_string())]))
            .map(|_| ()),
        "add_metadata",
    );
    read_only(collection.checkpoint(), "checkpoint");
    read_only(
        collection.journal_to(elsewhere.to_str().unwrap(), Durability::PerCall),
        "journal_to",
    );
    read_only(
        collection.save(own.to_str().unwrap()),
        "save into its own directory",
    );
    assert!(collection.contains(&held));
}

/// Each fixture opens read only through a medium that refuses writes,
/// under both kinds, with every record it recorded. No file of the
/// directory or its journal changes, and no lock file is created. Every
/// change is refused, and the collection reports no journal. A save into
/// another directory writes an unjournaled 5.0.0 copy, which opens
/// writable with the same records.
#[test]
fn a_fixture_on_a_medium_that_refuses_writes_opens_read_only() {
    for kind in KINDS {
        for name in FIXTURES {
            let temp = TempDir::new("read-only-tests");
            let path = copy_fixture(name, &temp.0);
            let folder = path.parent().unwrap().to_path_buf();
            let before = files_under(&[&folder]);
            let storage = RefusingStorage::at(&path, kind);
            let (collection, report) = load_through(&storage, &path, replay()).unwrap();
            let expected = fixture_expected(name);
            let format = expected["format_version"].as_str().unwrap();

            holds_fixture(&collection, name).unwrap();
            assert!(report.read_only.is_some(), "{name}");
            assert_eq!(report.upgraded_from, None, "{name}: nothing was upgraded");
            assert_eq!(report.format_version, format);
            let warning = report.read_only_warning(path.to_str().unwrap()).unwrap();
            assert!(
                warning.contains(&format!("stays at format {format}")),
                "{warning}"
            );
            assert_eq!(
                files_under(&[&folder]),
                before,
                "{name}: nothing on the medium changed"
            );
            assert_eq!(collection.journal_status(), None);
            assert!(!collection.stats().keys().any(|k| k.starts_with("journal_")));

            let dim = expected["dim"].as_u64().unwrap() as usize;
            refuses_every_change(&collection, &path, &temp.at("journal-elsewhere.zdb"), dim);

            let copy = temp.at("copy.zdb");
            collection.save(copy.to_str().unwrap()).unwrap();
            let m = manifest(&copy);
            assert_eq!(m["format_version"], json!("5.0.0"));
            assert!(m.get("journal").is_none());
            assert_eq!(
                m["identity"]["sequence"],
                json!(expected["torn_sequence"].as_u64().unwrap() - 1),
                "the sequence the replayed state holds"
            );
            drop(collection);
            let (writable, report) =
                Collection::recover(copy.to_str().unwrap(), None, Durability::PerCall).unwrap();
            assert_eq!(report.read_only, None);
            holds_fixture(&writable, name).unwrap();
            let added = writable.add_records(vec![record(9, dim)], vec![], false);
            assert_eq!(added.total_errors, 0, "{:?}", added.errors);
        }
    }
}

/// A 5.0.0 journaled directory with a torn tail and a roll a crash
/// interrupted opens read only with every committed record, and the torn
/// tail and the torn segment are read around and left as they are.
#[test]
fn a_journal_of_segments_with_a_torn_tail_and_a_torn_roll_opens_read_only() {
    let temp = TempDir::new("read-only-tests");
    let path = temp.at("segments.zdb");
    let declaration = Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap();
    let collection = Collection::build(declaration, None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    let records: Vec<ParsedRecord> = (0..6).map(|i| record(i, 2)).collect();
    assert_eq!(
        collection.add_records(records, vec![], false).total_errors,
        0
    );
    let held = collection.len();
    drop(collection);

    let storage = FsStorage::at(&path).unwrap();
    let dir = storage.journal_dir();
    let numbers = dir.segments().unwrap();
    let active = *numbers.last().unwrap();
    let whole = dir.read_segment(active).unwrap();
    // The sequence after six inserts and their commit, after the checkpoint
    // at zero.
    let next = 1 + 6 + 1;
    let journal = crate::journal::journal_path(&path).unwrap();
    let unchanged = |before: &Vec<(PathBuf, Vec<u8>)>| {
        for kind in KINDS {
            let refusing = RefusingStorage::at(&path, kind);
            let (collection, report) = load_through(&refusing, &path, replay()).unwrap();
            assert!(report.read_only.is_some());
            assert_eq!(collection.len(), held);
            drop(collection);
            assert_eq!(&files_under(&[&path, &journal]), before);
        }
    };

    // Half a record after the last commit, which the reader reads around.
    let mut torn = Vec::new();
    zeusdb_vector_core::encode_journal_record(
        next,
        zeusdb_vector_core::OperationKind::Clear,
        &[],
        &mut torn,
    );
    let mut bytes = whole.clone();
    bytes.extend_from_slice(&torn[..torn.len() / 2]);
    std::fs::write(dir.segment_path(active), &bytes).unwrap();
    unchanged(&files_under(&[&path, &journal]));

    // A segment numbered for the next sequence whose creation stopped
    // inside its header, after a segment that ends at a commit.
    std::fs::write(dir.segment_path(active), &whole).unwrap();
    std::fs::write(dir.segment_path(next), [0u8; 40]).unwrap();
    unchanged(&files_under(&[&path, &journal]));
}

/// A journal that holds no segment is noted, or its directory refused, on
/// such a medium as on any other, and nothing on the medium changes.
#[test]
fn a_journal_that_holds_no_segment_is_noted_or_refused_as_on_any_other_medium() {
    use std::cmp::Ordering::{Greater, Less};
    for kind in KINDS {
        let temp = TempDir::new("read-only-tests");
        let path = temp.at("empty.zdb");
        let declaration = Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap();
        let collection = Collection::build(declaration, None);
        collection.add_records(vec![record(0, 2)], vec![], false);
        collection
            .journal_to(path.to_str().unwrap(), Durability::PerCall)
            .unwrap();
        drop(collection);
        for segment in Segments::of(&path).files {
            std::fs::remove_file(segment).unwrap();
        }
        let before = files_under(&[&temp.0]);
        let storage = RefusingStorage::at(&path, kind);

        date_manifest(&path, Greater);
        let (opened, report) = load_through(&storage, &path, replay()).unwrap();
        assert_eq!(opened.len(), 1);
        assert!(report.read_only.is_some());
        assert!(matches!(report.notes[..], [Note::JournalEmpty(_)]));
        drop(opened);

        date_manifest(&path, Less);
        assert!(matches!(
            load_through(&storage, &path, replay()),
            Err(Error::JournalSegmentsMissing { .. })
        ));
        assert_eq!(files_under(&[&temp.0]), before);
    }
}

/// A journal beside the directory that the load does not read is noted on
/// such a medium as on any other, and nothing on the medium changes.
#[test]
fn a_journal_the_load_does_not_read_is_noted_as_on_any_other_medium() {
    for kind in KINDS {
        let temp = TempDir::new("read-only-tests");
        let source = copy_fixture(FIXTURES[0], &temp.0);
        let held = Collection::load_checkpoint_only(source.to_str().unwrap(), None).unwrap();
        let plain = temp.at("plain.zdb");
        held.save(plain.to_str().unwrap()).unwrap();
        let journaled = temp.at("segments.zdb");
        held.journal_to(journaled.to_str().unwrap(), Durability::PerCall)
            .unwrap();
        drop(held);
        let version_1 = FsStorage::at(&source).unwrap();
        let states = [(&plain, false), (&journaled, true)];
        for (path, read_only) in states {
            let storage = RefusingStorage::at(path, kind);
            let beside = storage.legacy_journal_path();
            std::fs::copy(version_1.legacy_journal_path(), beside).unwrap();
            let before = files_under(&[&temp.0]);
            let (_, report) = load_through(&storage, path, replay()).unwrap();
            assert_eq!(report.read_only.is_some(), read_only);
            let journal = beside.display().to_string();
            let note = if read_only {
                Note::LegacyJournalLeft(journal)
            } else {
                Note::JournalBeside(journal)
            };
            assert_eq!(report.notes, [note]);
            assert_eq!(files_under(&[&temp.0]), before);
        }
    }
}

/// Files that a load that writes moves into the quarantine stay where they
/// are on such a medium: the segments of a save that stopped, a journal of
/// format version 1 that ends below the directory's sequence, which the load
/// notes, and a stale segment under the name of the one a load begins. The
/// directory opens read only with every record, and no file changes.
#[test]
fn a_read_only_load_moves_no_journal_file() {
    for kind in KINDS {
        let temp = TempDir::new("read-only-tests");
        let path = copy_fixture(FIXTURES[0], &temp.0);
        let storage = RefusingStorage::at(&path, kind);
        let beside = storage.legacy_journal_path().to_path_buf();
        let version_1 = std::fs::read(&beside).unwrap();
        let open = |policy| Collection::recover_with(path.to_str().unwrap(), None, policy);
        let (upgraded, _) = open(replay()).unwrap();
        let owner = [("owner".to_string(), "test".to_string())];
        upgraded.add_metadata(owner.into()).unwrap();
        let old = Segments::of(&path);
        upgraded.checkpoint().unwrap();
        drop(upgraded);
        put_back(&path, &old);
        std::fs::write(&beside, &version_1).unwrap();
        let before = files_under(&[&temp.0]);
        let (opened, report) = load_through(&storage, &path, replay()).unwrap();
        holds_fixture(&opened, FIXTURES[0]).unwrap();
        assert!(report.read_only.is_some());
        let journal = beside.display().to_string();
        assert_eq!(report.notes, [Note::LegacyJournalLeft(journal)]);
        assert_eq!(files_under(&[&temp.0]), before);
        drop(opened);

        std::fs::remove_dir_all(journal_path(&path).unwrap().join("quarantine")).ok();
        std::fs::remove_file(&beside).unwrap();
        let (carried, _) = open(replay()).unwrap();
        with_a_torn_namesake(carried, &path);
        let before = files_under(&[&temp.0]);
        let (opened, report) = load_through(&storage, &path, replay()).unwrap();
        holds_fixture(&opened, FIXTURES[0]).unwrap();
        assert!(report.read_only.is_some());
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        assert_eq!(files_under(&[&temp.0]), before);
    }
}

/// The files of the directory at `path` and the segments beside it, each with
/// its bytes and its permissions.
fn files_and_permissions(path: &Path) -> Vec<(PathBuf, Vec<u8>, std::fs::Permissions)> {
    let mut files = files_under(&[path]);
    let segments = Segments::of(path);
    let named = segments.files.into_iter().map(PathBuf::from);
    files.extend(named.zip(segments.bytes));
    let permissions = |file: &Path| std::fs::metadata(file).unwrap().permissions();
    files
        .into_iter()
        .map(|(file, bytes)| (file.clone(), bytes, permissions(&file)))
        .collect()
}

/// Let the segments of the journal beside `directory` take writes, or none.
fn permit_writes(directory: &Path, permitted: bool) {
    for file in Segments::of(directory).files {
        let mut permissions = std::fs::metadata(&file).unwrap().permissions();
        permissions.set_readonly(!permitted);
        std::fs::set_permissions(&file, permissions).unwrap();
    }
}

/// A journaled directory at `path` that holds three records, all of them in
/// its last save, beside one segment that follows the save before, under the
/// name of the one a load begins. It takes no write, and is given back. It
/// holds part of a record, or its header alone.
fn beside_a_namesake_that_takes_no_write(path: &Path, header_alone: bool) -> Segments {
    let declaration = Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap();
    let collection = Collection::build(declaration, None);
    let dir = path.to_str().unwrap();
    collection.journal_to(dir, Durability::PerCall).unwrap();
    let added = collection.add_records((0..3).map(|i| record(i, 2)).collect(), vec![], false);
    assert_eq!(added.total_errors, 0);
    let mut stale = with_a_torn_namesake(collection, path);
    if header_alone {
        stale.bytes[0].truncate(128);
        put_back(path, &stale);
    }
    permit_writes(path, false);
    stale
}

/// A stale segment that takes no write, under the name of the one a load
/// begins, is given the permission of its owner. One with a byte past its
/// header is whole in the quarantine. The load stays writable and holds every
/// record.
#[test]
fn a_load_beside_a_stale_segment_that_takes_no_write_stays_writable() {
    for header_alone in [false, true] {
        let temp = TempDir::new("read-only-tests");
        let path = temp.at("index.zdb");
        let stale = beside_a_namesake_that_takes_no_write(&path, header_alone);
        let held = match header_alone {
            true => Default::default(),
            false => set_aside(&stale),
        };
        let open = || Collection::recover_with(path.to_str().unwrap(), None, replay()).unwrap();
        let (opened, report) = open();
        assert_eq!(report.read_only, None, "{header_alone}");
        assert_eq!(opened.len(), 3, "{header_alone}");
        assert_eq!(quarantine_of(&path), held, "{header_alone}");
        let added = opened.add_records(vec![record(3, 2)], vec![], false);
        assert_eq!(added.total_errors, 0, "{header_alone}: {:?}", added.errors);
        drop(opened);
        assert_eq!(open().0.len(), 4, "{header_alone}");
    }
}

/// A checkpoint with nothing recorded since the last one goes on where the
/// empty segment that one left takes no write.
#[test]
fn a_checkpoint_goes_on_where_its_empty_segment_takes_no_write() {
    let temp = TempDir::new("read-only-tests");
    let path = temp.at("index.zdb");
    let declaration = Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap();
    let collection = Collection::build(declaration, None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    collection.checkpoint().unwrap();
    permit_writes(&path, false);
    collection.checkpoint().unwrap();
    let added = collection.add_records(vec![record(0, 2)], vec![], false);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    drop(collection);
    let (opened, report) =
        Collection::recover_with(path.to_str().unwrap(), None, replay()).unwrap();
    assert_eq!((opened.len(), report.read_only), (1, None));
}

/// Where a stale segment under the name of the one a load begins takes no
/// write, and the system refuses its owner's permission or the write that
/// follows it, the directory opens read only with every record. Every file
/// keeps its bytes and its permissions, and the quarantine holds nothing.
#[test]
fn a_stale_segment_that_never_takes_a_write_leaves_the_load_read_only() {
    for refused in [1, 2] {
        let temp = TempDir::new("read-only-tests");
        let path = temp.at("index.zdb");
        beside_a_namesake_that_takes_no_write(&path, false);
        let before = files_and_permissions(&path);
        let storage = FaultyStorage::at(&path);
        storage.faults.opens_denied.arm(0, refused);
        storage.faults.permits_denied.arm(0, 2 - refused);
        let (opened, report) = load_through(&storage, &path, replay()).unwrap();
        assert!(report.read_only.is_some(), "{refused}");
        assert_eq!(opened.len(), 3, "{refused}");
        assert!(storage.faults.opens_denied.spent(), "{refused}");
        assert!(storage.faults.permits_denied.spent(), "{refused}");
        assert_eq!(files_and_permissions(&path), before, "{refused}");
        assert_eq!(quarantine_of(&path), Default::default(), "{refused}");
        permit_writes(&path, true);
    }
}

/// Where the copy of a stale segment fails after the segment was given its
/// owner's permission, the directory opens read only, and every file keeps
/// its bytes and its permissions. The next load reads the same signs, so it
/// notes a loss where the first one did and nowhere else.
#[test]
fn a_copy_that_fails_leaves_a_stale_segment_as_it_was() {
    use std::cmp::Ordering::{Equal, Less};
    for (saved, lost) in [(Less, true), (Equal, false)] {
        for fault in ["the folder", "its sync", "the sync of the copy"] {
            let temp = TempDir::new("read-only-tests");
            let path = temp.at("index.zdb");
            let stale = beside_a_namesake_that_takes_no_write(&path, false);
            date_manifest(&path, saved);
            let before = files_and_permissions(&path);
            let journal = journal_path(&path).unwrap().display().to_string();
            let state = format!("{fault}, {saved:?}");
            for load in 0..2 {
                let storage = FaultyStorage::at(&path);
                storage.faults.opens_denied.arm(0, 1);
                match fault {
                    "the folder" => storage.faults.quarantines.arm(0, 1),
                    "its sync" => storage.faults.quarantine_syncs.arm(0, 1),
                    _ => storage.faults.quarantine_syncs.arm(1, 1),
                }
                let (opened, report) = load_through(&storage, &path, replay()).unwrap();
                assert!(report.read_only.is_some(), "{state}, load {load}");
                assert_eq!(opened.len(), 3, "{state}, load {load}");
                let noted = lost.then(|| Note::JournalEarlier(journal.clone()));
                assert_eq!(report.notes, Vec::from_iter(noted), "{state}, load {load}");
                assert_eq!(files_and_permissions(&path), before, "{state}, load {load}");
            }
            let (opened, report) =
                Collection::recover_with(path.to_str().unwrap(), None, replay()).unwrap();
            assert_eq!((opened.len(), report.read_only), (3, None), "{state}");
            assert_eq!(report.notes.len(), usize::from(lost), "{state}");
            assert_eq!(quarantine_of(&path), set_aside(&stale), "{state}");
        }
    }
}

/// A directory below format 5.0.0 beside a journal that holds a segment opens
/// where the load writes nothing: on such a medium, where the medium refuses
/// the upgrade's first write alone, at the largest generation, and with a
/// feature that this build does not know and its manifest marks `read_only`.
/// A load and a repair hold the records of the directory's own journal and
/// note the other one, and no file changes. Where the load can write, it is
/// refused.
#[test]
fn a_directory_below_5_0_0_beside_a_journal_with_a_segment_opens_read_only() {
    let name = FIXTURES[2];
    let temp = TempDir::new("read-only-tests");
    let path = copy_fixture(name, &temp.at("beside"));
    let dir = path.to_str().unwrap();
    let journal = journal_path(&path).unwrap();
    let upgraded = copy_fixture(name, &temp.at("upgraded"));
    drop(Collection::recover(upgraded.to_str().unwrap(), None, Durability::PerCall).unwrap());
    copy_tree(&journal_path(&upgraded).unwrap(), &journal);
    let files = || {
        let mut files = files_under(&[path.parent().unwrap()]);
        files.retain(|(file, _)| file.extension().is_none_or(|kind| kind != "zdblock"));
        files
    };
    let opens = |storage: &dyn Storage| {
        let before = files();
        for policy in [replay(), JournalPolicy::Repair(Durability::PerCall)] {
            let (opened, report) = load_through(storage, &path, policy).unwrap();
            holds_fixture(&opened, name).unwrap();
            drop(opened);
            assert!(report.read_only.is_some());
            let journal = journal.display().to_string();
            assert_eq!(report.notes[0], Note::SegmentsBeside(journal.clone()));
            let [warning]: [String; 1] = report.journal_warnings(dir).try_into().unwrap();
            let named = format!(
                "The directory {dir} is at format 4.0.0, and the journal beside it at {journal} \
                 belongs to another directory that was at that path. The index holds the changes \
                 of the directory and of its own journal, and none of the others."
            );
            assert!(warning.starts_with(&named), "{warning}");
            assert_eq!(files(), before);
        }
    };
    for kind in KINDS {
        opens(&RefusingStorage::at(&path, kind));
        opens(&Fails {
            inner: FsStorage::at(&path).unwrap(),
            at: FailAt::Probe(kind),
        });
    }
    let storage = FsStorage::at(&path).unwrap();
    let saved = std::fs::read(path.join("manifest.json")).unwrap();
    let edits: [fn(&mut Value); 2] = [
        |manifest| manifest["identity"]["generation"] = json!(u64::MAX),
        |manifest| manifest["features"]["probe"] = json!("read_only"),
    ];
    for edit in edits {
        rewrite_manifest(&path, edit);
        opens(&storage);
        std::fs::write(path.join("manifest.json"), &saved).unwrap();
    }
    assert!(matches!(
        load_through(&storage, &path, replay()),
        Err(Error::UpgradeBesideJournal { .. })
    ));
}

/// The checkpoint alone of each fixture, and a directory with no journal,
/// open on such a medium as on any other: nothing ties their collection to
/// the directory, so it is not read only.
#[test]
fn a_checkpoint_alone_and_an_unjournaled_directory_open_as_on_any_other_medium() {
    for name in FIXTURES {
        let temp = TempDir::new("read-only-tests");
        let path = copy_fixture(name, &temp.0);
        let storage = RefusingStorage::at(&path, KINDS[0]);
        let (collection, report) =
            load_through(&storage, &path, JournalPolicy::CheckpointOnly).unwrap();
        assert_eq!(report.read_only, None, "{name}");
        assert_eq!(
            collection.len() as u64,
            fixture_expected(name)["checkpoint_records"]
                .as_u64()
                .unwrap()
        );
    }
    let temp = TempDir::new("read-only-tests");
    let path = temp.at("plain.zdb");
    let collection = Collection::build(
        Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap(),
        None,
    );
    let records: Vec<ParsedRecord> = (0..3).map(|i| record(i, 2)).collect();
    assert_eq!(
        collection.add_records(records, vec![], false).total_errors,
        0
    );
    collection.save(path.to_str().unwrap()).unwrap();
    drop(collection);
    let storage = RefusingStorage::at(&path, KINDS[1]);
    let (collection, report) = load_through(&storage, &path, replay()).unwrap();
    assert_eq!(report.read_only, None);
    assert_eq!(collection.len(), 3);
    let added = collection.add_records(vec![record(7, 2)], vec![], false);
    assert_eq!(
        added.total_errors, 0,
        "an unjournaled collection takes changes"
    );
}

/// Where a storage of the filesystem fails, with the kind it fails with.
#[derive(Clone, Copy, Debug)]
enum FailAt {
    /// The probe of a checkpoint's first write.
    Probe(io::ErrorKind),
    /// The journal's directory, once the probe has passed.
    CreateJournal(io::ErrorKind),
    /// Opening the journal's last segment for writing.
    OpenSegment(io::ErrorKind),
    /// Deleting the journal of format version 1 once an upgrade commits.
    RemoveLegacy(io::ErrorKind),
}

/// A storage of the filesystem, its lock among it, that fails at one write.
#[derive(Debug)]
struct Fails {
    inner: FsStorage,
    at: FailAt,
}

fn failure(kind: io::ErrorKind) -> io::Error {
    io::Error::new(kind, "the device refused it")
}

/// The journal's directory of a `Fails` that fails at opening a segment.
#[derive(Debug)]
struct OpenFails {
    inner: Box<dyn JournalDir>,
    kind: io::ErrorKind,
}

impl JournalDir for OpenFails {
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn segments(&self) -> io::Result<Vec<u64>> {
        self.inner.segments()
    }
    fn read_segment(&self, number: u64) -> io::Result<Vec<u8>> {
        self.inner.read_segment(number)
    }
    fn create_segment(&self, number: u64) -> io::Result<Box<dyn zeusdb_vector_core::JournalFile>> {
        self.inner.create_segment(number)
    }
    fn open_segment(&self, _number: u64) -> io::Result<Box<dyn zeusdb_vector_core::JournalFile>> {
        Err(failure(self.kind))
    }
    fn remove_segment(&self, number: u64) -> io::Result<()> {
        self.inner.remove_segment(number)
    }
    fn sync(&self) -> io::Result<()> {
        self.inner.sync()
    }
    fn set_segment_aside(&self, number: u64, folder: &str) -> io::Result<()> {
        self.inner.set_segment_aside(number, folder)
    }
    fn segment_path(&self, number: u64) -> PathBuf {
        self.inner.segment_path(number)
    }
    fn create_quarantine(&self, folder: &str) -> io::Result<()> {
        self.inner.create_quarantine(folder)
    }
    fn quarantine(&self) -> Box<dyn Dir> {
        self.inner.quarantine()
    }
    fn quarantine_folders(&self) -> io::Result<Vec<String>> {
        self.inner.quarantine_folders()
    }
    fn sync_quarantine(&self, folder: &str) -> io::Result<()> {
        self.inner.sync_quarantine(folder)
    }
}

impl Storage for Fails {
    fn recover(&self) -> Result<bool, Error> {
        self.inner.recover()
    }
    fn exists(&self) -> bool {
        self.inner.exists()
    }
    fn aside_exists(&self) -> bool {
        self.inner.aside_exists()
    }
    fn dir(&self) -> &dyn Dir {
        self.inner.dir()
    }
    fn aside_dir(&self) -> &dyn Dir {
        self.inner.aside_dir()
    }
    fn stage(&self) -> Result<Box<dyn Staged>, Error> {
        self.inner.stage()
    }
    fn foreign_target(&self) -> Option<String> {
        self.inner.foreign_target()
    }
    fn probe_writable(&self) -> io::Result<()> {
        match self.at {
            FailAt::Probe(kind) => Err(failure(kind)),
            _ => self.inner.probe_writable(),
        }
    }
    fn journal_path(&self) -> &Path {
        self.inner.journal_path()
    }
    fn names_journal(&self, journal: &Path) -> bool {
        self.inner.names_journal(journal)
    }
    fn journal_exists(&self) -> bool {
        self.inner.journal_exists()
    }
    fn journal_changed_since_save(&self) -> bool {
        self.inner.journal_changed_since_save()
    }
    fn journal_changed_since_segment(&self, number: u64) -> bool {
        self.inner.journal_changed_since_segment(number)
    }
    fn create_journal(&self) -> io::Result<()> {
        match self.at {
            FailAt::CreateJournal(kind) => Err(failure(kind)),
            _ => self.inner.create_journal(),
        }
    }
    fn remove_empty_journal(&self) -> io::Result<()> {
        self.inner.remove_empty_journal()
    }
    fn journal_dir(&self) -> Box<dyn JournalDir> {
        match self.at {
            FailAt::OpenSegment(kind) => Box::new(OpenFails {
                inner: self.inner.journal_dir(),
                kind,
            }),
            _ => self.inner.journal_dir(),
        }
    }
    fn legacy_journal_path(&self) -> &Path {
        self.inner.legacy_journal_path()
    }
    fn legacy_journal_exists(&self) -> bool {
        self.inner.legacy_journal_exists()
    }
    fn read_legacy_journal(&self) -> io::Result<Vec<u8>> {
        self.inner.read_legacy_journal()
    }
    fn remove_legacy_journal(&self) -> io::Result<()> {
        match self.at {
            FailAt::RemoveLegacy(kind) => Err(failure(kind)),
            _ => self.inner.remove_legacy_journal(),
        }
    }
    fn set_legacy_journal_aside(&self, folder: &str) -> io::Result<()> {
        match self.at {
            FailAt::RemoveLegacy(kind) => Err(failure(kind)),
            _ => self.inner.set_legacy_journal_aside(folder),
        }
    }
    fn sync_in_place(&self) -> io::Result<()> {
        self.inner.sync_in_place()
    }
    fn cut_legacy_journal(&self, len: u64) -> io::Result<()> {
        self.inner.cut_legacy_journal(len)
    }
    fn lock_path(&self) -> &Path {
        self.inner.lock_path()
    }
    fn lock(&self, mode: LockMode, holder: &str) -> Result<Locked, LockFailure> {
        self.inner.lock(mode, holder)
    }
}

/// A failure of another kind at the load's first write refuses the
/// load rather than opening it read only, at the upgrade's probe. At the
/// journal's last segment opened for writing it opens the load with that
/// segment kept and counted, and the journal takes nothing until a
/// checkpoint moves past it. A refusal of writes at a write after the first
/// refuses the load, since a medium that refuses part way must not leave
/// half an upgrade read as a whole one.
#[test]
fn a_failure_that_is_not_a_refusal_of_writes_refuses_the_load() {
    let refused = |name: &str, at: FailAt| {
        let temp = TempDir::new("read-only-tests");
        let path = copy_fixture(name, &temp.0);
        let storage = Fails {
            inner: FsStorage::at(&path).unwrap(),
            at,
        };
        match load_through(&storage, &path, replay()) {
            Err(error) => {
                assert!(
                    error.to_string().contains("the device refused it"),
                    "{error}"
                );
                assert_eq!(manifest(&path)["format_version"], json!("3.0.0"));
            }
            Ok((_, report)) => panic!("{at:?}: expected a refusal, got {report:?}"),
        }
    };
    refused(FIXTURES[0], FailAt::Probe(io::ErrorKind::Other));
    refused(FIXTURES[0], FailAt::CreateJournal(io::ErrorKind::Other));
    refused(
        FIXTURES[0],
        FailAt::CreateJournal(io::ErrorKind::ReadOnlyFilesystem),
    );
    refused(
        FIXTURES[0],
        FailAt::CreateJournal(io::ErrorKind::PermissionDenied),
    );

    // A 5.0.0 directory whose last segment will not open for another reason
    // opens, and its journal takes nothing until a checkpoint.
    let temp = TempDir::new("read-only-tests");
    let path = copy_fixture(FIXTURES[0], &temp.0);
    let (upgraded, _) =
        Collection::recover(path.to_str().unwrap(), None, Durability::PerCall).unwrap();
    drop(upgraded);
    let storage = Fails {
        inner: FsStorage::at(&path).unwrap(),
        at: FailAt::OpenSegment(io::ErrorKind::Other),
    };
    let (kept, report) = load_through(&storage, &path, replay())
        .unwrap_or_else(|error| panic!("expected the load to open, got {error}"));
    assert!(
        report.read_only.is_none(),
        "a failure of another kind at the last segment is not read only"
    );
    let refused = kept.add_records(vec![record(0, kept.dim())], vec![], false);
    assert_eq!(refused.total_errors, 1, "the journal takes nothing");
    assert!(
        refused.errors[0].contains("the device refused it"),
        "{:?}",
        refused.errors
    );
    drop(kept);
    for kind in KINDS {
        let storage = Fails {
            inner: FsStorage::at(&path).unwrap(),
            at: FailAt::OpenSegment(kind),
        };
        let (_, report) = load_through(&storage, &path, replay()).unwrap();
        assert!(
            report.read_only.is_some(),
            "{kind:?} at the first write is read only"
        );
    }
}

/// A writer holding the directory exclusive, here a journaled collection
/// in this process, refuses a load through a medium that refuses writes with
/// `CollectionLocked`, since the load still takes the shared lock it can.
#[test]
fn a_held_directory_refuses_a_read_only_load() {
    let temp = TempDir::new("read-only-tests");
    let path = temp.at("held.zdb");
    let collection = Collection::build(
        Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap(),
        None,
    );
    collection
        .journal_to(path.to_str().unwrap(), Durability::PerCall)
        .unwrap();
    let storage = RefusingStorage::at(&path, KINDS[0]);
    assert!(matches!(
        load_through(&storage, &path, replay()),
        Err(Error::CollectionLocked { .. })
    ));
    drop(collection);
    let (opened, report) = load_through(&storage, &path, replay()).unwrap();
    assert!(report.read_only.is_some());
    assert_eq!(opened.len(), 0);
}

/// On Linux and macOS, the real permissions: the folder holding a
/// fixture at mode 0555 and every file at 0444. Skipped where the process
/// can write there regardless, which is a process running as root.
#[cfg(unix)]
#[test]
fn a_fixture_under_real_read_only_permissions_opens_read_only() {
    use std::os::unix::fs::PermissionsExt;
    let temp = TempDir::new("read-only-tests");
    let path = copy_fixture(FIXTURES[2], &temp.0);
    let folder = path.parent().unwrap().to_path_buf();
    let set = |mode_dir: u32, mode_file: u32| {
        for (file, _) in files_under(&[&folder]) {
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode_file)).unwrap();
        }
        let mut dirs = vec![folder.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_dir() {
                    dirs.push(entry.path());
                }
            }
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode_dir)).unwrap();
        }
    };
    set(0o555, 0o444);
    if std::fs::write(folder.join("probe"), b"x").is_ok() {
        let _ = std::fs::remove_file(folder.join("probe"));
        set(0o755, 0o644);
        eprintln!("skipped: this process writes through read-only permissions");
        return;
    }
    let before = files_under(&[&folder]);
    let result = Collection::recover(path.to_str().unwrap(), None, Durability::PerCall);
    let after = files_under(&[&folder]);
    set(0o755, 0o644);
    let (collection, report) = result.unwrap();
    assert!(report.read_only.is_some());
    holds_fixture(&collection, FIXTURES[2]).unwrap();
    assert_eq!(after, before);
}

/// A journal of format version 1 the system will not delete is left
/// with a warning once its upgrade has committed, and the next load that can
/// delete it does, since the directory holds every record in it. The
/// refusal is injected through the load's storage, under both kinds.
#[test]
fn a_version_1_journal_the_system_will_not_delete_is_left_after_the_upgrade() {
    let name = FIXTURES[0];
    for kind in KINDS {
        let temp = TempDir::new("read-only-tests");
        let path = copy_fixture(name, &temp.0);
        let wal = FsStorage::at(&path)
            .unwrap()
            .legacy_journal_path()
            .to_path_buf();
        let storage = Fails {
            inner: FsStorage::at(&path).unwrap(),
            at: FailAt::RemoveLegacy(kind),
        };
        let (upgraded, report) = load_through(&storage, &path, replay()).unwrap();
        assert!(report.upgraded_from.is_some());
        assert_eq!(report.read_only, None, "the upgrade had already committed");
        holds_fixture(&upgraded, name).unwrap();
        assert_eq!(manifest(&path)["format_version"], json!("5.0.0"));
        assert!(wal.exists(), "the file the system would not delete is left");
        drop(upgraded);

        let (reopened, report) =
            Collection::recover(path.to_str().unwrap(), None, Durability::PerCall).unwrap();
        assert_eq!(report.upgraded_from, None);
        holds_fixture(&reopened, name).unwrap();
        assert!(!wal.exists(), "the next load deleted it");
    }
}

/// The test above on Windows, with the system's own refusal: the file held
/// open by another handle that does not share deletion. The read-only
/// attribute does not block a deletion through this toolchain's standard
/// library, which ignores it.
#[cfg(windows)]
#[test]
fn a_version_1_journal_held_open_on_windows_is_left_after_the_upgrade() {
    use std::os::windows::fs::OpenOptionsExt;
    let name = FIXTURES[0];
    let temp = TempDir::new("read-only-tests");
    let path = copy_fixture(name, &temp.0);
    let wal = FsStorage::at(&path)
        .unwrap()
        .legacy_journal_path()
        .to_path_buf();
    // FILE_SHARE_READ alone, so no other handle may delete the file.
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0x0000_0001)
        .open(&wal)
        .unwrap();
    let (upgraded, report) =
        Collection::recover(path.to_str().unwrap(), None, Durability::PerCall).unwrap();
    assert!(report.upgraded_from.is_some());
    holds_fixture(&upgraded, name).unwrap();
    drop(upgraded);
    assert!(wal.exists(), "the handle kept the file");
    drop(held);
    let (reopened, _) =
        Collection::recover(path.to_str().unwrap(), None, Durability::PerCall).unwrap();
    holds_fixture(&reopened, name).unwrap();
    assert!(!wal.exists());
}

/// The sibling a save killed between its two renames leaves the directory
/// at, `<name>.zdbold`.
fn aside_of(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.zdbold", path.display()))
}

/// A directory a save killed between its two renames left only at
/// `<name>.zdbold` opens through a medium that refuses writes, under both
/// kinds, read where it stands: nothing on the medium moves or changes and
/// no lock file is created. A journaled one replays its journal in memory
/// and opens read only, and an unjournaled one and the checkpoint alone of a
/// journaled one open as a directory in place does on such a medium.
#[test]
fn a_directory_a_killed_save_left_aside_opens_where_it_stands_on_a_medium_that_refuses_writes() {
    for kind in KINDS {
        for name in FIXTURES {
            let temp = TempDir::new("read-only-tests");
            let path = copy_fixture(name, &temp.0);
            std::fs::rename(&path, aside_of(&path)).unwrap();
            let folder = path.parent().unwrap().to_path_buf();
            let before = files_under(&[&folder]);
            let storage = RefusingStorage::at(&path, kind);
            let (collection, report) = load_through(&storage, &path, replay())
                .unwrap_or_else(|error| panic!("{name} {kind:?}: the load is refused: {error}"));
            holds_fixture(&collection, name).unwrap();
            assert!(report.read_only.is_some(), "{name}");
            assert!(
                !report.restored_from_aside,
                "{name}: nothing was moved back"
            );
            drop(collection);
            let (alone, report) =
                load_through(&storage, &path, JournalPolicy::CheckpointOnly).unwrap();
            assert_eq!(report.read_only, None, "{name}");
            assert_eq!(
                alone.len() as u64,
                fixture_expected(name)["checkpoint_records"]
                    .as_u64()
                    .unwrap()
            );
            drop(alone);
            assert_eq!(
                files_under(&[&folder]),
                before,
                "{name}: nothing on the medium changed"
            );
        }

        let temp = TempDir::new("read-only-tests");
        let journaled = temp.at("journaled.zdb");
        let plain = temp.at("plain.zdb");
        let declaration = || Declaration::validate(2, "l2", 4, 50, 100, vec![]).unwrap();
        let collection = Collection::build(declaration(), None);
        collection
            .journal_to(journaled.to_str().unwrap(), Durability::PerCall)
            .unwrap();
        let records: Vec<ParsedRecord> = (0..4).map(|i| record(i, 2)).collect();
        assert_eq!(
            collection.add_records(records, vec![], false).total_errors,
            0
        );
        drop(collection);
        let collection = Collection::build(declaration(), None);
        let records: Vec<ParsedRecord> = (0..3).map(|i| record(i, 2)).collect();
        assert_eq!(
            collection.add_records(records, vec![], false).total_errors,
            0
        );
        collection.save(plain.to_str().unwrap()).unwrap();
        drop(collection);
        for path in [&journaled, &plain] {
            std::fs::rename(path, aside_of(path)).unwrap();
        }
        let before = files_under(&[&temp.0]);
        let (opened, report) =
            load_through(&RefusingStorage::at(&journaled, kind), &journaled, replay()).unwrap();
        assert!(report.read_only.is_some());
        assert_eq!(opened.len(), 4);
        refuses_every_change(&opened, &journaled, &temp.at("elsewhere.zdb"), 2);
        drop(opened);
        let (opened, report) =
            load_through(&RefusingStorage::at(&plain, kind), &plain, replay()).unwrap();
        assert_eq!(report.read_only, None);
        assert!(!report.restored_from_aside);
        assert_eq!(opened.len(), 3);
        drop(opened);
        assert_eq!(
            files_under(&[&temp.0]),
            before,
            "nothing on the medium changed"
        );
    }
}

/// The test above on Linux and macOS, with the real permissions: the folder
/// holding a fixture a killed save left at `<name>.zdbold`, at mode 0555 and
/// every file at 0444. Skipped where the process can write there regardless,
/// which is a process running as root.
#[cfg(unix)]
#[test]
fn a_fixture_left_aside_under_real_read_only_permissions_opens_where_it_stands() {
    use std::os::unix::fs::PermissionsExt;
    let temp = TempDir::new("read-only-tests");
    let path = copy_fixture(FIXTURES[2], &temp.0);
    std::fs::rename(&path, aside_of(&path)).unwrap();
    let folder = path.parent().unwrap().to_path_buf();
    let set = |mode_dir: u32, mode_file: u32| {
        for (file, _) in files_under(&[&folder]) {
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode_file)).unwrap();
        }
        let mut dirs = vec![folder.clone()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_dir() {
                    dirs.push(entry.path());
                }
            }
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode_dir)).unwrap();
        }
    };
    set(0o555, 0o444);
    if std::fs::write(folder.join("probe"), b"x").is_ok() {
        let _ = std::fs::remove_file(folder.join("probe"));
        set(0o755, 0o644);
        eprintln!("skipped: this process writes through read-only permissions");
        return;
    }
    let before = files_under(&[&folder]);
    let result = Collection::recover(path.to_str().unwrap(), None, Durability::PerCall);
    let after = files_under(&[&folder]);
    set(0o755, 0o644);
    let (collection, report) = result.unwrap();
    assert!(report.read_only.is_some());
    assert!(!report.restored_from_aside);
    holds_fixture(&collection, FIXTURES[2]).unwrap();
    assert_eq!(after, before);
}

/// The withdrawal after a refused append returns as it is every refusal of
/// a sink that takes no record, under each of its five causes, and leaves no
/// fault, so a later removal meets the sink's own refusal and not a fault's
/// words.
#[test]
fn a_sink_that_takes_no_record_leaves_no_fault_whatever_its_cause() {
    use super::OperationSink;
    use crate::journal::{PastBound, ReadOnlyCause, ReadOnlySink};
    use zeusdb_vector_core::OperationKind;

    let causes = [
        (
            "medium",
            ReadOnlyCause::Medium("the medium refuses writes".to_string()),
        ),
        (
            "features",
            ReadOnlyCause::Features(vec!["unknown".to_string()]),
        ),
        ("generation", ReadOnlyCause::Generation(u64::MAX)),
        (
            "bound",
            ReadOnlyCause::Bound(PastBound {
                file: "vectors.bin".to_string(),
                detail: "a value".to_string(),
                allowed: "2^62".to_string(),
            }),
        ),
        (
            "space name",
            ReadOnlyCause::SpaceName("../outside".to_string()),
        ),
    ];
    for (label, cause) in causes {
        let declaration = Declaration::validate(4, "l2", 4, 50, 100, vec![]).unwrap();
        let collection = Collection::build(declaration, None);
        let added = collection.add_records(vec![record(0, 4)], vec![], false);
        assert_eq!(added.total_errors, 0, "{label}");
        let mut sink = ReadOnlySink::new(PathBuf::from("held.zdb"), cause, 0);
        let refusal = sink.append(OperationKind::Insert, &[]).unwrap_err();
        let words = refusal.to_string();
        assert!(collection.attach_sink(Box::new(sink)).is_none(), "{label}");
        assert_eq!(
            collection.withdraw_records(refusal).to_string(),
            words,
            "{label}"
        );
        assert!(
            collection.sink_fault().is_none(),
            "{label}: the refusal left a fault"
        );
        let removed = collection.remove_points(&["new0".to_string()]);
        assert_eq!(
            removed.map_err(|error| error.to_string()),
            Err(words),
            "{label}"
        );
    }
}
