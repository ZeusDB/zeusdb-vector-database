//! A directory and the journal beside it.
//!
//! What a checkpoint writes, what pairs the two, what is refused and what a
//! recovery gives back. The crashes are next door in `crash_tests`; nothing
//! here kills a process, and many rules here are reached by copying,
//! renaming or editing a directory or its journal.
//!
//! Every call's records are closed by a commit record, which takes a
//! sequence like any other, so a call of ten records reaches eleven
//! sequences.

#![allow(clippy::disallowed_types)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;
use zeusdb_vector_core::{
    directory_sync_faults, CommitMode, Error, FsStorage, JournalWriter, Operation, SparseVector,
    Storage, DUMP_FILENAME, MAX_INTERNAL_ID, SEGMENT_HEADER_BYTES,
};
use zeusdb_vector_sparse::SparseConfig;
use zeusdb_vector_text::SimpleTokenizer;

use super::journal_support::{
    after_a_failed_roll, aside_folder, copy_journaled, copy_tree, date_file, date_manifest,
    expected_of, files_under, manifest, put_back, quarantine_of, rewrite_manifest, set_aside,
    warned, with_a_torn_namesake, FaultyStorage, LoweredPayload, RefusingStorage, Segments,
    TempDir,
};
use super::{Collection, Declaration, ParsedRecord, SparseHalf};
use crate::journal::{journal_path, Durability, JournalPolicy, Note};

// ============================================================================
// FIXTURES
// ============================================================================

fn declaration() -> Declaration {
    Declaration::validate(2, "l2", 4, 50, 100, vec!["cat".to_string()]).unwrap()
}

fn record(i: usize) -> ParsedRecord {
    ParsedRecord {
        id: format!("r{i}"),
        vector: vec![i as f32 * 0.25, (i % 5) as f32],
        sparse: None,
        metadata: HashMap::from([
            (
                "cat".to_string(),
                json!(if i.is_multiple_of(2) { "a" } else { "b" }),
            ),
            ("i".to_string(), json!(i)),
        ]),
    }
}

fn add(collection: &Collection, range: std::ops::Range<usize>) {
    let records: Vec<ParsedRecord> = range.map(record).collect();
    let added = collection.add_records(records, vec![], false);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
}

/// Every id the collection holds, in order, with its internal id.
fn ids(collection: &Collection) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = collection
        .internal_ids()
        .into_iter()
        .map(|(internal, id)| (id, internal))
        .collect();
    out.sort();
    out
}

/// A journaled collection at `dir`, with the empty checkpoint written.
fn journaled(dir: &Path) -> Collection {
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(dir.to_str().unwrap(), Durability::default())
        .unwrap();
    collection
}

fn recover(path: &Path) -> Result<(Collection, crate::Recovery), Error> {
    Collection::recover(path.to_str().unwrap(), None, Durability::default())
}

/// The one warning that a load of `dir` gives of its journal.
fn one_warning(report: &crate::Recovery, dir: &str) -> String {
    let [warning]: [String; 1] = report.journal_warnings(dir).try_into().unwrap();
    warning
}

/// A load that does not repair, and one that does.
fn loads() -> [JournalPolicy; 2] {
    [
        JournalPolicy::Replay(Durability::default()),
        JournalPolicy::Repair(Durability::default()),
    ]
}

/// Empty the journal beside `path` of segments and put back `segments`,
/// each by its number.
fn restore_segments(path: &Path, segments: &Segments) {
    for file in Segments::of(path).files {
        std::fs::remove_file(file).unwrap();
    }
    put_back(path, segments);
}

/// Append, by hand, records closed by a commit to the journal beside `path`,
/// as a process writing a journal of its own would.
fn append_by_hand(path: &Path, operations: &[Operation]) {
    let segments = Segments::of(path);
    let expected = expected_of(path);
    let contents = segments.read(&expected).unwrap();
    let storage = FsStorage::at(path).unwrap();
    let mut writer = JournalWriter::resume(
        storage.journal_dir(),
        expected.collection_id,
        expected.base,
        &contents,
    )
    .unwrap();
    for operation in operations {
        let mut payload = Vec::new();
        operation.encode(&mut payload);
        writer.append(operation.kind(), &payload).unwrap();
    }
    writer.commit(CommitMode::Sync).unwrap();
}

// ============================================================================
// WHAT A CHECKPOINT WRITES
// ============================================================================

/// Turning the journal on writes the checkpoint it replays onto, and that
/// checkpoint names the journal, the collection and the sequence. The
/// journal is a directory holding one segment, a header naming the
/// checkpoint, and the lock file sits beside the directory.
#[test]
fn opening_a_journal_writes_the_empty_checkpoint_it_replays_onto() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("fresh.zdb");
    let collection = journaled(&path);

    assert!(path.is_dir(), "the checkpoint's directory exists");
    assert!(path.join("manifest.json").is_file());
    assert!(path.join("config.json").is_file());
    // An empty index dumps no graph.
    assert!(!path.join(DUMP_FILENAME).exists());
    let journal = journal_path(&path).unwrap();
    assert!(journal.is_dir(), "the journal is a directory beside it");
    assert_eq!(journal, temp.at("fresh.zdb.zdbjournal"));
    assert!(
        temp.at("fresh.zdb.zdblock").is_file(),
        "the lock file beside it"
    );
    let segments = Segments::of(&path);
    assert_eq!(segments.numbers, vec![1]);
    assert!(segments.files[0].ends_with("00000000000000000001.zdbseg"));
    assert_eq!(
        segments.total_bytes(),
        SEGMENT_HEADER_BYTES as u64,
        "a journal with no record is one segment's header alone"
    );
    let header = zeusdb_vector_core::read_segment_header(&segments.bytes[0], "s").unwrap();
    assert_eq!(
        header.base,
        expected_of(&path).base,
        "it names the checkpoint"
    );

    let m = manifest(&path);
    assert_eq!(m["format_version"], json!("5.0.0"));
    assert_eq!(m["features"], json!({"journal": "incompatible"}));
    assert_eq!(m["journal"]["file"], json!("fresh.zdb.zdbjournal"));
    assert_eq!(m["journal"]["sequence"], json!(0));
    assert_eq!(m["identity"]["sequence"], json!(0));
    assert_eq!(
        m["journal"]["collection_id"],
        json!(format!("{:032x}", collection.collection_id()))
    );
    assert_eq!(
        m["journal"]["collection_id"],
        m["identity"]["collection_id"]
    );
    assert_eq!(collection.journal_sequence(), 0);
}

/// A save of a collection holding no journal lists no feature, carries no
/// `journal` field at all, and records sequence zero in its identity.
#[test]
fn a_directory_saved_without_a_journal_carries_no_journal_field() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("plain.zdb");
    let collection = Collection::build(declaration(), None);
    add(&collection, 0..20);
    collection.save(path.to_str().unwrap()).unwrap();

    let m = manifest(&path);
    assert_eq!(m["features"], json!({}));
    assert_eq!(m["identity"]["sequence"], json!(0));
    assert!(
        m.as_object().unwrap().get("journal").is_none(),
        "the field is absent rather than null"
    );
    assert!(!journal_path(&path).unwrap().exists());
    assert!(Collection::load(path.to_str().unwrap()).is_ok());
}

/// A checkpoint syncs the journal, names the sequence it had reached, and
/// rolls the journal onto one segment naming it, which holds nothing.
#[test]
fn a_checkpoint_names_the_sequence_it_synced_and_rolls_the_journal() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("checkpoint.zdb");
    let collection = journaled(&path);

    add(&collection, 0..10);
    assert!(
        Segments::of(&path).total_bytes() > SEGMENT_HEADER_BYTES as u64,
        "ten records are in the journal"
    );

    collection.save(path.to_str().unwrap()).unwrap();
    assert_eq!(
        collection.journal_sequence(),
        11,
        "ten records and their commit, eleven sequences"
    );
    let m = manifest(&path);
    assert_eq!(m["journal"]["sequence"], json!(11));
    assert_eq!(m["identity"]["sequence"], json!(11));
    let segments = Segments::of(&path);
    assert_eq!(
        segments.numbers,
        vec![12],
        "the roll deleted the segment it held"
    );
    assert_eq!(segments.total_bytes(), SEGMENT_HEADER_BYTES as u64);
    let header = zeusdb_vector_core::read_segment_header(&segments.bytes[0], "s").unwrap();
    assert_eq!(header.base, expected_of(&path).base);
    assert_eq!(header.base.sequence, 11);

    // And it keeps going from there.
    add(&collection, 10..15);
    collection.save(path.to_str().unwrap()).unwrap();
    assert_eq!(collection.journal_sequence(), 17);
    assert_eq!(manifest(&path)["journal"]["sequence"], json!(17));
    assert_eq!(Segments::of(&path).numbers, vec![18]);
}

// ============================================================================
// WHAT A RECOVERY GIVES BACK
// ============================================================================

/// A collection recovered from a checkpoint and the records past it is the
/// collection the script built, id for id and page for page.
#[test]
fn a_recovered_collection_is_the_collection_the_script_built() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("replay.zdb");
    let collection = journaled(&path);
    add(&collection, 0..30);
    collection.save(path.to_str().unwrap()).unwrap();
    // Past the checkpoint: inserts, a removal, a metadata replacement, a
    // compaction and the index metadata.
    add(&collection, 30..45);
    collection
        .remove_points(&["r3".to_string(), "r4".to_string()])
        .unwrap();
    collection
        .update_metadata("r5", HashMap::from([("cat".to_string(), json!("z"))]))
        .unwrap();
    collection.compact().unwrap();
    add(&collection, 45..50);
    collection
        .add_metadata(HashMap::from([("owner".to_string(), "test".to_string())]))
        .unwrap();

    let before = ids(&collection);
    let before_pages = page(&collection);
    let before_counter = collection.id_counter();
    drop(collection);

    let (recovered, report) = recover(&path).unwrap();
    assert_eq!(report.checkpoint_sequence, 31);
    assert_eq!(
        report.replayed, 24,
        "15 inserts, a removal, a replacement, a compaction, 5 inserts and the index metadata"
    );
    assert_eq!(report.withdrawn, 0);
    assert_eq!(report.skipped, 0, "the checkpoint rolled past what it held");
    assert_eq!(report.damage, None);
    assert_eq!(report.segments, 1);
    assert!(!report.graph_rebuilt);
    assert_eq!(report.checkpoint_taken, None);
    assert_eq!(report.format_version, "5.0.0");
    assert_eq!(ids(&recovered), before);
    assert_eq!(page(&recovered), before_pages);
    assert_eq!(recovered.id_counter(), before_counter);
    assert_eq!(recovered.metadata("owner").as_deref(), Some("test"));
}

/// A collection that never checkpoints again still opens, because opening
/// the journal wrote the checkpoint the whole journal replays onto.
#[test]
fn a_collection_that_never_saves_again_replays_in_full() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("never.zdb");
    let collection = journaled(&path);
    add(&collection, 0..25);
    let before = ids(&collection);
    drop(collection);

    let (recovered, report) = recover(&path).unwrap();
    assert_eq!(report.checkpoint_sequence, 0);
    assert_eq!(report.replayed, 25);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.first_sequence, 1);
    assert_eq!(ids(&recovered), before);
}

/// A process killed between a checkpoint's commit and its roll leaves the
/// segments the checkpoint holds and none naming it. They are stale: every
/// record in them is skipped, and the open creates the segment the roll would
/// have. It moves them whole into a folder of the quarantine, which one log
/// record names, and notes nothing. The records appended after it survive
/// without a further checkpoint.
#[test]
fn the_segments_of_a_stopped_save_are_set_aside_with_a_log_record() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("skip.zdb");
    let collection = journaled(&path);
    add(&collection, 0..8);
    let before_the_save = Segments::of(&path);
    collection.save(path.to_str().unwrap()).unwrap();
    assert_eq!(collection.journal_sequence(), 9);
    let before = ids(&collection);
    drop(collection);

    restore_segments(&path, &before_the_save);
    date_manifest(&path, std::cmp::Ordering::Greater);
    assert_eq!(Segments::of(&path).numbers, vec![1]);
    let (recovered, said) = warned(|| recover(&path));
    let (recovered, report) = recovered.unwrap();
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(quarantine_of(&path), set_aside(&before_the_save));
    let [record] = &said[..] else {
        panic!("one log record is made: {said:?}")
    };
    let journal = journal_path(&path).unwrap();
    let folder = journal
        .join("quarantine")
        .join(aside_folder(&before_the_save));
    assert_eq!(
        *record,
        format!(
            "message=The journal holds segments that follow another save, and nothing on the disk \
             shows that the directory holds every change in them; they go whole into the \
             quarantine folder. Where a save stopped or failed before it deleted them, nothing is \
             missing and the folder can be deleted operation=\"journal_set_aside\" journal={} \
             segments=[1] quarantine={} ",
            journal.display(),
            folder.display()
        )
    );
    assert_eq!(report.checkpoint_sequence, 9);
    assert_eq!(report.skipped, 8, "the checkpoint already holds every one");
    assert_eq!(report.replayed, 0);
    assert_eq!(report.records_in_journal, 0);
    assert_eq!(ids(&recovered), before);
    assert_eq!(
        Segments::of(&path).numbers,
        vec![10],
        "the stale segment moved and the one naming the checkpoint was created"
    );

    add(&recovered, 8..11);
    assert_eq!(
        recovered.journal_sequence(),
        9,
        "no checkpoint has run since"
    );
    let after = ids(&recovered);
    drop(recovered);
    let (reopened, report) = recover(&path).unwrap();
    assert_eq!(report.replayed, 3);
    assert_eq!(ids(&reopened), after);
}

/// A process killed inside a checkpoint's deletion leaves the segment naming
/// it beside some it holds, and the open moves those into the quarantine and
/// notes nothing, whichever of the save and the journal's directory changed
/// last.
#[test]
fn a_stale_segment_beside_the_new_one_is_set_aside_at_the_next_open() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("beside.zdb");
    let collection = journaled(&path);
    add(&collection, 0..5);
    let old = Segments::of(&path);
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 5..7);
    let before = ids(&collection);
    drop(collection);

    std::fs::write(&old.files[0], &old.bytes[0]).unwrap();
    date_manifest(&path, std::cmp::Ordering::Less);
    assert_eq!(Segments::of(&path).numbers, vec![1, 7]);
    let (recovered, report) = recover(&path).unwrap();
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(quarantine_of(&path), set_aside(&old));
    assert_eq!(report.skipped, 5);
    assert_eq!(report.replayed, 2);
    assert_eq!(ids(&recovered), before);
    assert_eq!(Segments::of(&path).numbers, vec![7]);
}

/// A process killed while a checkpoint creates its segment leaves a last file
/// with no whole header beside the segments the checkpoint holds. The open
/// writes that one again, moves the others into the quarantine, and notes the
/// last file alone, whichever of the save and the journal's directory changed
/// last.
#[test]
fn a_save_that_stopped_inside_its_new_segment_notes_that_segment_alone() {
    use std::cmp::Ordering::{Greater, Less};
    for saved in [Less, Greater] {
        for left in [0, 60] {
            let temp = TempDir::new("journal-tests");
            let path = temp.at("cut.zdb");
            let collection = journaled(&path);
            add(&collection, 0..5);
            let old = Segments::of(&path);
            collection.checkpoint().unwrap();
            let before = ids(&collection);
            drop(collection);
            let new = Segments::of(&path);
            std::fs::write(&new.files[0], &new.bytes[0][..left]).unwrap();
            put_back(&path, &old);
            date_manifest(&path, saved);
            let (recovered, report) = recover(&path).unwrap();
            assert_eq!(report.notes, [Note::SegmentCut(new.files[0].clone())]);
            assert_eq!(ids(&recovered), before);
            assert_eq!(quarantine_of(&path), set_aside(&old));
            assert_eq!(Segments::of(&path).bytes, new.bytes);
        }
    }
}

/// The warning of a load of the directory `dir` that moved the segments of
/// `segments` out of its journal.
fn moved(dir: &str, segments: &Segments) -> String {
    let journal = journal_path(Path::new(dir)).unwrap();
    let folder = aside_folder(segments);
    let snapshot = folder.strip_suffix("-aside").unwrap();
    format!(
        "The journal of the directory {dir} at {} held segment files of another save, and nothing \
         on the disk shows that the directory holds every change in them. They are in {} now, and \
         this load replayed nothing from them. If a save stopped or failed before it deleted \
         those files, or the system did not let it delete them, nothing is missing, and you can \
         delete that folder. If segment files of this journal were removed or replaced, drop this \
         index, put them back over any of the same name, and load the directory again. To get the \
         changes in that folder, find the directory whose manifest.json has \"snapshot\": \
         \"{snapshot}\", put it at another path, move the files into a folder beside it with the \
         same name and .zdbjournal at the end, and load that path.",
        journal.display(),
        journal.join("quarantine").join(&folder).display()
    )
}

/// Two histories of one collection that part at one checkpoint. The one at
/// `index.zdb` takes a call of `taken` records, a checkpoint and one call
/// more. The one at `other.zdb` takes a call of one record, `r10`, and its
/// segment, given back, is copied beside those of the first.
fn two_histories(temp: &TempDir, taken: usize) -> (PathBuf, PathBuf, Segments) {
    let path = temp.at("index.zdb");
    let collection = journaled(&path);
    add(&collection, 0..2);
    collection.checkpoint().unwrap();
    drop(collection);
    let other = copy_journaled(&path, "other.zdb");
    let (taking, _) = recover(&other).unwrap();
    add(&taking, 10..11);
    drop(taking);
    let segments = Segments::of(&other);
    let (carried, _) = recover(&path).unwrap();
    add(&carried, 2..2 + taken);
    carried.checkpoint().unwrap();
    add(&carried, 20..21);
    drop(carried);
    put_back(&path, &segments);
    (path, other, segments)
}

/// Segments of another history of the collection that end before the save do
/// go into the quarantine, whole, with one warning that names the folder and
/// the save they follow. The index holds the changes of its own history, and
/// the next load finds nothing to say.
#[test]
fn the_segments_of_another_history_are_set_aside_with_a_warning() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let (path, _, segments) = two_histories(&temp, 3);
        let dir = path.to_str().unwrap();
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 6);
        assert!(!opened.contains("r10") && opened.contains("r20"));
        assert_eq!(one_warning(&report, dir), moved(dir, &segments));
        assert_eq!(quarantine_of(&path), set_aside(&segments));
        assert_eq!(Segments::of(&path).numbers, vec![8]);
        drop(opened);

        let (again, report) = recover(&path).unwrap();
        assert_eq!(again.len(), 6);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        assert_eq!(quarantine_of(&path), set_aside(&segments));
    }
}

/// Segments of another history that end at the sequence of the save look as
/// those of a save that stopped do, and go into the quarantine whole, with a
/// log record and no note.
#[test]
fn a_history_that_ends_at_the_same_number_is_set_aside_with_a_log_record() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let (path, _, segments) = two_histories(&temp, 1);
        let dir = path.to_str().unwrap();
        let (opened, said) = warned(|| Collection::recover_with(dir, None, policy));
        let (opened, report) = opened.unwrap();
        assert_eq!(opened.len(), 4);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        assert_eq!(quarantine_of(&path), set_aside(&segments));
        let named = "operation=\"journal_set_aside\"";
        assert!(said.iter().any(|record| record.contains(named)), "{said:?}");
    }
}

/// The files of such a folder hold every change of the history they came
/// from. Beside the directory whose snapshot the warning names, in a folder of
/// its name with `.zdbjournal` at the end, a load replays them.
#[test]
fn segments_set_aside_replay_beside_the_directory_they_follow() {
    let temp = TempDir::new("journal-tests");
    let (path, other, segments) = two_histories(&temp, 3);
    drop(recover(&path).unwrap());
    let folder = aside_folder(&segments);
    assert_eq!(
        format!("{:032x}-aside", expected_of(&other).base.snapshot),
        folder
    );
    let again = temp.at("again.zdb");
    copy_tree(&other, &again);
    let held = journal_path(&path).unwrap().join("quarantine").join(folder);
    std::fs::rename(held, journal_path(&again).unwrap()).unwrap();
    let (opened, report) = recover(&again).unwrap();
    assert_eq!(report.replayed, 1);
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert!(opened.contains("r10") && opened.len() == 3);
}

/// A checkpoint whose directory is in place and whose segment the system
/// refused leaves the segments it holds. The load moves them into the
/// quarantine with a warning, whether that checkpoint failed once, where its
/// segment was created and removed again, or two in a row did, so that the
/// segments follow the save before the last one. No change is missing.
#[test]
fn the_segments_a_failed_checkpoint_left_are_set_aside_with_a_warning() {
    use std::cmp::Ordering::{Greater, Less};
    for (failed, saved) in [(1, Less), (2, Greater)] {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("failed.zdb");
        let dir = path.to_str().unwrap();
        drop(journaled(&path));
        let storage = FaultyStorage::at(&path);
        let policy = JournalPolicy::Replay(Durability::default());
        let (collection, _) = crate::persistence::load_from(&storage, dir, None, policy).unwrap();
        add(&collection, 0..3);
        let left = Segments::of(&path);
        storage.faults.creates.arm(0, failed);
        for _ in 0..failed {
            assert!(collection.checkpoint().is_err());
        }
        drop(collection);
        date_manifest(&path, saved);
        let (opened, report) = recover(&path).unwrap();
        assert_eq!(opened.len(), 3);
        assert_eq!(one_warning(&report, dir), moved(dir, &left));
        assert_eq!(quarantine_of(&path), set_aside(&left));
    }
}

/// A stale segment with bytes under the name of the segment that the load
/// begins, which a call that stopped inside its first record leaves, goes
/// whole into the quarantine before the load writes over it.
#[test]
fn a_stale_segment_under_the_new_name_goes_whole_into_the_quarantine() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("index.zdb");
    let collection = journaled(&path);
    add(&collection, 0..2);
    let segments = with_a_torn_namesake(collection, &path);
    let (opened, report) = recover(&path).unwrap();
    assert_eq!(opened.len(), 2);
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(quarantine_of(&path), set_aside(&segments));
    add(&opened, 5..6);
    drop(opened);
    assert_eq!(Segments::of(&path).numbers, segments.numbers);
    assert_eq!(recover(&path).unwrap().0.len(), 3);
}

/// Calls that finish leave the journal with no quarantine folder: a journal
/// begun, changes over several segments, saves and checkpoints with a change
/// between and with none, a backup, a load and a repair with nothing to set
/// aside.
#[test]
fn calls_that_finish_leave_no_quarantine_folder() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("index.zdb");
    let backup = temp.at("backup.zdb");
    zeusdb_vector_core::set_segment_roll_bytes(256);
    let collection = journaled(&path);
    zeusdb_vector_core::set_segment_roll_bytes(0);
    for i in 0..5 {
        add(&collection, i..i + 1);
    }
    assert!(Segments::of(&path).numbers.len() > 1);
    collection.checkpoint().unwrap();
    collection.checkpoint().unwrap();
    add(&collection, 5..6);
    collection.save(path.to_str().unwrap()).unwrap();
    collection.backup(backup.to_str().unwrap()).unwrap();
    add(&collection, 6..7);
    drop(collection);
    for policy in loads() {
        let (opened, _) = Collection::recover_with(path.to_str().unwrap(), None, policy).unwrap();
        assert_eq!(opened.len(), 7);
        opened.checkpoint().unwrap();
    }
    drop(recover(&backup).unwrap());
    for directory in [&path, &backup] {
        let folder = journal_path(directory).unwrap().join("quarantine");
        assert!(!folder.exists(), "{}", folder.display());
    }
}

// ============================================================================
// WHAT PAIRS A DIRECTORY WITH ITS JOURNAL
// ============================================================================

/// A journal from another index is refused by content, whatever it is named.
#[test]
fn a_journal_from_another_index_is_refused() {
    let temp = TempDir::new("journal-tests");
    let one = temp.at("one.zdb");
    let two = temp.at("two.zdb");
    let a = journaled(&one);
    add(&a, 0..6);
    let b = journaled(&two);
    add(&b, 0..6);
    let a_id = a.collection_id();
    let b_id = b.collection_id();
    assert_ne!(a_id, b_id, "two collections draw two ids");
    drop(a);
    drop(b);

    // The other index's journal, under this one's name.
    std::fs::remove_dir_all(journal_path(&one).unwrap()).unwrap();
    copy_tree(&journal_path(&two).unwrap(), &journal_path(&one).unwrap());
    match recover(&one) {
        Err(Error::JournalNotThisCollection {
            journal_id,
            directory_id,
            ..
        }) => {
            assert_eq!(journal_id, format!("{b_id:032x}"));
            assert_eq!(directory_id, format!("{a_id:032x}"));
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// A journal of another history of the same collection is refused naming
/// both checkpoints, which is a journal written after another checkpoint of
/// the collection and copied beside this one.
///
/// A takes five records into its journal alone. Its checkpoint is opened
/// alone, which keeps the collection's id, and journaled to B, whose journal
/// takes the index metadata alone, so B's id counter stays at A's. A's
/// journal copied over B's names A's checkpoint and holds records above B's
/// sequence.
#[test]
fn a_journal_of_another_history_of_the_collection_is_refused_naming_both_checkpoints() {
    let temp = TempDir::new("journal-tests");
    let a_path = temp.at("a.zdb");
    let b_path = temp.at("b.zdb");
    let a = journaled(&a_path);
    add(&a, 0..5);
    drop(a);
    let b = Collection::load_checkpoint_only(a_path.to_str().unwrap(), None).unwrap();
    b.journal_to(b_path.to_str().unwrap(), Durability::default())
        .unwrap();
    b.add_metadata(HashMap::from([("owner".to_string(), "b".to_string())]))
        .unwrap();
    assert_eq!(b.collection_id(), expected_of(&a_path).collection_id);
    drop(b);
    let a_snapshot = expected_of(&a_path).base.snapshot;
    let b_snapshot = expected_of(&b_path).base.snapshot;
    assert_ne!(a_snapshot, b_snapshot);

    std::fs::remove_dir_all(journal_path(&b_path).unwrap()).unwrap();
    copy_tree(
        &journal_path(&a_path).unwrap(),
        &journal_path(&b_path).unwrap(),
    );
    match recover(&b_path) {
        Err(Error::JournalNotThisCheckpoint { detail, .. }) => {
            assert!(detail.contains(&format!("{a_snapshot:032x}")), "{detail}");
            assert!(detail.contains(&format!("{b_snapshot:032x}")), "{detail}");
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// A journal copied beside an older directory of its own collection, and
/// one of another branch copied beside a newer directory, are each refused,
/// since each holds records above the directory's sequence after another
/// checkpoint than the directory's.
#[test]
fn a_journal_copied_beside_an_older_or_a_newer_directory_is_refused() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("lineage.zdb");
    let collection = journaled(&path);
    add(&collection, 0..4);
    collection.save(path.to_str().unwrap()).unwrap();
    // The directory and journal as the first checkpoint left them.
    let first = copy_journaled(&path, "first.zdb");
    add(&collection, 4..8);
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 8..10);
    drop(collection);

    // The current journal, after the second checkpoint, beside the first.
    let older = temp.at("older.zdb");
    copy_tree(&first, &older);
    copy_tree(
        &journal_path(&path).unwrap(),
        &journal_path(&older).unwrap(),
    );
    assert!(matches!(
        recover(&older),
        Err(Error::JournalNotThisCheckpoint { .. })
    ));

    // A branch from the first checkpoint, which took records of its own,
    // beside the second.
    let (branch, _) = recover(&first).unwrap();
    add(&branch, 20..30);
    drop(branch);
    let newer = temp.at("newer.zdb");
    copy_tree(&path, &newer);
    copy_tree(
        &journal_path(&first).unwrap(),
        &journal_path(&newer).unwrap(),
    );
    assert!(matches!(
        recover(&newer),
        Err(Error::JournalNotThisCheckpoint { .. })
    ));
}

/// A directory copied without its journal is refused by name, and the
/// checkpoint alone opens when the caller asks for it.
#[test]
fn a_directory_whose_manifest_names_an_absent_journal_is_refused() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("copied.zdb");
    let collection = journaled(&path);
    add(&collection, 0..10);
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 10..14);
    drop(collection);
    std::fs::remove_dir_all(journal_path(&path).unwrap()).unwrap();

    match Collection::load(path.to_str().unwrap()) {
        Err(Error::JournalMissing {
            recorded, sequence, ..
        }) => {
            assert_eq!(recorded, "copied.zdb.zdbjournal");
            assert_eq!(sequence, 11);
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    let message = Collection::load(path.to_str().unwrap())
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("copied.zdb.zdbjournal"), "{message}");
    assert!(
        message.ends_with(
            "Put the journal back beside the directory, or open the directory as of its last save \
             with load(checkpoint_only=True)."
        ),
        "{message}"
    );

    // The checkpoint alone, by name, holds what the checkpoint held.
    let checkpoint = Collection::load_checkpoint_only(path.to_str().unwrap(), None).unwrap();
    assert_eq!(checkpoint.len(), 10);
    assert_eq!(checkpoint.journal_sequence(), 11);
}

/// A journaled directory at `path` whose journal's one segment is removed,
/// with that segment. The last save holds three records, at sequence four
/// where `past_zero` and at zero otherwise, and the segment two more.
fn without_its_segment(path: &Path, past_zero: bool) -> Segments {
    let collection = Collection::build(declaration(), None);
    let journal = |collection: &Collection| {
        collection
            .journal_to(path.to_str().unwrap(), Durability::default())
            .unwrap()
    };
    if past_zero {
        journal(&collection);
        add(&collection, 0..3);
        collection.checkpoint().unwrap();
    } else {
        add(&collection, 0..3);
        journal(&collection);
    }
    add(&collection, 3..5);
    drop(collection);
    let segments = Segments::of(path);
    assert_eq!(segments.numbers.len(), 1);
    std::fs::remove_file(&segments.files[0]).unwrap();
    segments
}

/// A directory whose journal holds no segment is refused by name where a
/// save or a load had written one there, by a load that repairs as by one
/// that does not, and nothing is written. A sequence past zero shows that one
/// was written, whichever of the save and the journal's directory changed
/// last, and at zero a journal's directory that changed after the save does.
/// The checkpoint alone opens when the caller asks for it, and with the
/// segment put back the load replays it.
#[test]
fn a_directory_whose_journal_lost_its_segments_is_refused() {
    use std::cmp::Ordering::{Equal, Greater, Less};
    for (past_zero, saved) in [(false, Less), (true, Less), (true, Equal), (true, Greater)] {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("lost.zdb");
        let dir = path.to_str().unwrap();
        let journal = journal_path(&path).unwrap();
        let segments = without_its_segment(&path, past_zero);
        date_manifest(&path, saved);
        let reached = if past_zero { 4 } else { 0 };
        let before = files_under(&[&path, &journal]);
        for policy in [
            JournalPolicy::Replay(Durability::default()),
            JournalPolicy::Repair(Durability::default()),
        ] {
            let refusal = match Collection::recover_with(dir, None, policy) {
                Err(refusal @ Error::JournalSegmentsMissing { .. }) => refusal.to_string(),
                other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
            };
            let named = format!(
                "The directory {dir} was saved with a journal, and the journal at {} holds no \
                 segment. Any change after sequence {reached} was in a segment",
                journal.display()
            );
            assert!(refusal.starts_with(&named), "{refusal}");
            assert_eq!(
                files_under(&[&path, &journal]),
                before,
                "nothing was written"
            );
        }

        let checkpoint = Collection::load_checkpoint_only(dir, None).unwrap();
        assert_eq!(checkpoint.len(), 3);
        assert_eq!(checkpoint.journal_sequence(), reached);
        drop(checkpoint);
        restore_segments(&path, &segments);
        let (whole, report) = recover(&path).unwrap();
        assert_eq!(whole.len(), 5);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
    }
}

/// An index whose load is refused for the segments its journal lost is
/// journaled again at its own path from its last save, by the checkpoint
/// alone and then `journal_to`, and its directory then opens with what the
/// new journal records.
#[test]
fn a_directory_whose_journal_lost_its_segments_is_journaled_again_from_its_last_save() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("again.zdb");
    let dir = path.to_str().unwrap();
    without_its_segment(&path, true);
    assert!(matches!(
        recover(&path),
        Err(Error::JournalSegmentsMissing { .. })
    ));
    let checkpoint = Collection::load_checkpoint_only(dir, None).unwrap();
    checkpoint.journal_to(dir, Durability::default()).unwrap();
    add(&checkpoint, 5..7);
    let before = ids(&checkpoint);
    assert_eq!(before.len(), 5);
    drop(checkpoint);
    let (again, report) = recover(&path).unwrap();
    assert_eq!(ids(&again), before);
    assert_eq!(report.replayed, 2);
}

/// A `journal_to` that stopped once its save was in place and before it
/// wrote its first segment leaves a directory at sequence zero and a
/// journal's directory that holds no segment and did not change after the
/// save. The load opens every record the save wrote, notes the journal,
/// and journals on. The next load notes nothing, and a segment put back over
/// the one the load wrote replays.
#[test]
fn a_journal_that_stopped_before_its_first_segment_opens_and_is_noted() {
    use std::cmp::Ordering::{Equal, Greater};
    for saved in [Equal, Greater] {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("stopped.zdb");
        let dir = path.to_str().unwrap();
        let journal = journal_path(&path).unwrap();
        let journal = journal.to_str().unwrap();
        let segments = without_its_segment(&path, false);
        date_manifest(&path, saved);
        let (opened, report) = recover(&path).unwrap();
        assert_eq!(opened.len(), 3);
        assert_eq!(report.notes, [Note::JournalEmpty(journal.to_string())]);
        let warning = one_warning(&report, dir);
        let named = format!(
            "The journal of the directory {dir} at {journal} holds no segment, so the index holds \
             what the last save wrote."
        );
        assert!(warning.starts_with(&named), "{warning}");
        add(&opened, 5..7);
        let before = ids(&opened);
        drop(opened);

        let (carried, report) = recover(&path).unwrap();
        assert_eq!(ids(&carried), before);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        drop(carried);
        restore_segments(&path, &segments);
        let (whole, report) = recover(&path).unwrap();
        assert_eq!(report.replayed, 2);
        assert!(whole.contains("r3") && whole.contains("r4"));
    }
}

/// A journal whose last segment is empty, ends inside its header or holds no
/// valid header opens with every record of the segments before it, and the
/// load notes that segment. The next load notes nothing, and with the whole
/// segment put back the load replays it.
#[test]
fn a_last_segment_with_no_whole_header_is_noted() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("cut.zdb");
    let dir = path.to_str().unwrap();
    zeusdb_vector_core::set_segment_roll_bytes(256);
    let collection = journaled(&path);
    zeusdb_vector_core::set_segment_roll_bytes(0);
    for i in 0..5 {
        add(&collection, i..i + 1);
    }
    drop(collection);
    let segments = Segments::of(&path);
    let last = segments.files.last().unwrap();
    let whole = segments.bytes.last().unwrap();
    // Each call before the last segment is a record and its commit.
    let before = (*segments.numbers.last().unwrap() as usize - 1) / 2;
    assert!((1..5).contains(&before), "{:?}", segments.numbers);
    let mut invalid = whole[..SEGMENT_HEADER_BYTES].to_vec();
    invalid[40] ^= 0x40;
    for left in [&[][..], &whole[..60], &invalid] {
        for policy in loads() {
            restore_segments(&path, &segments);
            std::fs::write(last, left).unwrap();
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), before);
            assert_eq!(report.notes, [Note::SegmentCut(last.clone())]);
            let warning = one_warning(&report, dir);
            let named = format!(
                "The journal of the directory {dir} ends in a segment with no whole header, {last}, \
                 so the index holds every change before that segment and none from it."
            );
            assert!(warning.starts_with(&named), "{warning}");
            drop(opened);
            let (opened, report) = recover(&path).unwrap();
            assert_eq!(opened.len(), before);
            assert!(report.notes.is_empty(), "{:?}", report.notes);
        }
    }
    restore_segments(&path, &segments);
    let (opened, report) = recover(&path).unwrap();
    assert_eq!(opened.len(), 5);
    assert!(report.notes.is_empty(), "{:?}", report.notes);
}

/// A journal that ends in a full segment with none after it opens with every
/// record of the segments it holds. The load notes the full segment where the
/// journal's directory changed after it, and with the next segment put back
/// the load replays that one. A process that stopped before it created the
/// next segment, and a creation that the system refused, leave the journal's
/// directory as it was, and the load notes nothing.
#[test]
fn a_full_last_segment_with_none_after_it_is_noted() {
    use std::cmp::Ordering::{Equal, Greater, Less};
    const FULL: u64 = 256;
    let temp = TempDir::new("journal-tests");
    let path = temp.at("full.zdb");
    let dir = path.to_str().unwrap();
    zeusdb_vector_core::set_segment_roll_bytes(FULL);
    let collection = journaled(&path);
    for i in 0..5 {
        add(&collection, i..i + 1);
    }
    drop(collection);
    let segments = Segments::of(&path);
    let [_, full, last] = &segments.files[..] else {
        panic!("{:?}", segments.numbers)
    };
    // Each call before the last segment is a record and its commit.
    let before = (segments.numbers[2] as usize - 1) / 2;
    assert!((1..5).contains(&before), "{:?}", segments.numbers);
    for (written, noted) in [(Less, true), (Equal, false), (Greater, false)] {
        for policy in loads() {
            restore_segments(&path, &segments);
            std::fs::remove_file(last).unwrap();
            date_file(Path::new(full), &path, written);
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), before);
            if noted {
                assert_eq!(report.notes, [Note::SegmentFull(full.clone())]);
                let warning = one_warning(&report, dir);
                let named = format!(
                    "The journal of the directory {dir} ends in a full segment, {full}, and no \
                     other follows it, so the index holds every change through that segment."
                );
                assert!(warning.starts_with(&named), "{warning}");
            } else {
                assert!(report.notes.is_empty(), "{:?}", report.notes);
            }
            drop(opened);
            std::fs::write(last, &segments.bytes[2]).unwrap();
            let (opened, report) = recover(&path).unwrap();
            assert_eq!(opened.len(), 5);
            assert!(report.notes.is_empty(), "{:?}", report.notes);
        }
    }

    // One segment that no writer sealed yet is what a process leaves that
    // stopped before it created the next one.
    let path = temp.at("stopped.zdb");
    let dir = path.to_str().unwrap();
    zeusdb_vector_core::set_segment_roll_bytes(0);
    let collection = journaled(&path);
    add(&collection, 0..5);
    drop(collection);
    zeusdb_vector_core::set_segment_roll_bytes(FULL);
    let storage = FaultyStorage::at(&path);
    let opens = |records: usize, notes: &[Note]| {
        let policy = JournalPolicy::Replay(Durability::default());
        let (opened, report) = crate::persistence::load_from(&storage, dir, None, policy).unwrap();
        assert_eq!(opened.len(), records);
        assert_eq!(report.notes, notes);
        opened
    };
    let opened = opens(5, &[]);
    storage.faults.creates.arm(0, 1);
    add(&opened, 5..6);
    assert!(storage.faults.creates.spent());
    drop(opened);
    let opened = opens(6, &[]);

    // A segment whose header the system refused is removed again, so the
    // load notes the full one, though the journal holds every record. The
    // next call starts the next segment, and the load after it notes nothing.
    storage.faults.writes.arm(2, 1);
    add(&opened, 6..7);
    assert!(storage.faults.writes.spent());
    drop(opened);
    let full = Segments::of(&path).files.remove(0);
    date_file(Path::new(&full), &path, Less);
    let opened = opens(7, &[Note::SegmentFull(full)]);
    add(&opened, 7..8);
    drop(opened);
    opens(8, &[]);
    zeusdb_vector_core::set_segment_roll_bytes(0);
}

/// A journal that holds only segments of an earlier save opens with what the
/// last save wrote. The load notes it where its directory changed after the
/// save, where the segments follow another save than the one just before, and
/// where they end before a change that the save holds. A save that stopped
/// before it started the next segment leaves none of these signs, and the
/// load notes nothing. A segment with a record in it goes into the
/// quarantine, and the note then names the folder. With the segment of the
/// last save put back, the load replays it.
#[test]
fn a_journal_with_only_segments_of_an_earlier_save_is_noted() {
    use std::cmp::Ordering::{Equal, Greater, Less};
    for (saves, whole, saved, noted) in [
        (1, true, Less, true),
        (2, true, Greater, true),
        (1, false, Greater, true),
        (1, true, Equal, false),
        (1, true, Greater, false),
    ] {
        for policy in loads() {
            let temp = TempDir::new("journal-tests");
            let path = temp.at("earlier.zdb");
            let dir = path.to_str().unwrap();
            let collection = journaled(&path);
            let mut earlier = Segments::of(&path);
            add(&collection, 0..1);
            if whole {
                earlier = Segments::of(&path);
            }
            for i in 1..=saves {
                collection.checkpoint().unwrap();
                add(&collection, i..i + 1);
            }
            drop(collection);
            let current = Segments::of(&path);
            restore_segments(&path, &earlier);
            date_manifest(&path, saved);

            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), saves);
            if whole {
                assert_eq!(quarantine_of(&path), set_aside(&earlier));
            }
            if noted && whole {
                assert_eq!(one_warning(&report, dir), moved(dir, &earlier));
            } else if noted {
                let journal = journal_path(&path).unwrap().display().to_string();
                let warning = one_warning(&report, dir);
                let named = format!(
                    "The journal of the directory {dir} at {journal} holds only segments of an \
                     earlier save, so the index holds what the last save wrote."
                );
                assert!(warning.starts_with(&named), "{warning}");
                assert_eq!(report.notes, [Note::JournalEarlier(journal)]);
            } else {
                assert!(report.notes.is_empty(), "{:?}", report.notes);
            }
            drop(opened);
            restore_segments(&path, &current);
            let (opened, report) = recover(&path).unwrap();
            assert_eq!(opened.len(), saves + 1);
            assert!(report.notes.is_empty(), "{:?}", report.notes);
        }
    }
}

/// An earlier copy of a segment, written over the one that a checkpoint with
/// nothing recorded since the last one began under the same name, is noted.
/// The load opens with what that checkpoint wrote.
#[test]
fn an_earlier_copy_written_over_the_segment_of_a_checkpoint_with_no_change_is_noted() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("written-over.zdb");
    let collection = journaled(&path);
    add(&collection, 0..1);
    collection.checkpoint().unwrap();
    let earlier = Segments::of(&path);
    collection.checkpoint().unwrap();
    let current = Segments::of(&path);
    assert_eq!(current.numbers, earlier.numbers);
    let began = std::fs::metadata(&current.files[0]).unwrap().modified();
    let manifest = std::fs::File::options()
        .write(true)
        .open(path.join("manifest.json"));
    let just_before = began.unwrap() - std::time::Duration::from_micros(1);
    manifest.unwrap().set_modified(just_before).unwrap();
    add(&collection, 1..2);
    drop(collection);
    put_back(&path, &earlier);
    let (opened, report) = recover(&path).unwrap();
    assert_eq!(opened.len(), 1);
    let journal = journal_path(&path).unwrap().display().to_string();
    assert_eq!(report.notes, [Note::JournalEarlier(journal)]);
}

/// A directory put back beside the journal of a later save, whose segment
/// holds no record, opens with what the directory holds, and the load notes
/// the sequence of the later save. Where no change lies between the two
/// saves, the load notes nothing. The directory of the later save opens
/// again once it is back.
#[test]
fn a_journal_of_a_later_save_with_no_record_is_noted() {
    for changed in [true, false] {
        for policy in loads() {
            let temp = TempDir::new("journal-tests");
            let path = temp.at("put-back.zdb");
            let dir = path.to_str().unwrap();
            let collection = journaled(&path);
            add(&collection, 0..3);
            collection.checkpoint().unwrap();
            let (earlier, later) = (temp.at("earlier.zdb"), temp.at("later.zdb"));
            copy_tree(&path, &earlier);
            if changed {
                add(&collection, 3..5);
            }
            collection.checkpoint().unwrap();
            drop(collection);
            std::fs::rename(&path, &later).unwrap();
            std::fs::rename(&earlier, &path).unwrap();

            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), 3);
            if changed {
                let journal = journal_path(&path).unwrap().display().to_string();
                let warning = one_warning(&report, dir);
                let named = format!(
                    "The directory {dir} holds the changes up to sequence 4, and so does the \
                     index. Its journal at {journal} follows a later save, at sequence 7, and \
                     holds none of the changes between the two."
                );
                assert!(warning.starts_with(&named), "{warning}");
                let note = Note::JournalLater {
                    journal,
                    kept: 4,
                    later: 7,
                };
                assert_eq!(report.notes, [note]);
            } else {
                assert!(report.notes.is_empty(), "{:?}", report.notes);
            }
            drop(opened);
            std::fs::remove_dir_all(&path).unwrap();
            std::fs::rename(&later, &path).unwrap();
            let (opened, _) = recover(&path).unwrap();
            assert_eq!(opened.len(), if changed { 5 } else { 3 });
        }
    }
}

/// A journaled directory at `path` that holds three records, at sequence
/// four, put back beside the journal of a later save, at sequence seven,
/// whose one segment holds no record.
fn beside_a_later_save(temp: &TempDir, path: &Path) {
    let collection = journaled(path);
    add(&collection, 0..3);
    collection.checkpoint().unwrap();
    let earlier = temp.at("earlier.zdb");
    copy_tree(path, &earlier);
    add(&collection, 3..5);
    collection.checkpoint().unwrap();
    drop(collection);
    assert_eq!(Segments::of(path).numbers, [8]);
    std::fs::remove_dir_all(path).unwrap();
    std::fs::rename(&earlier, path).unwrap();
}

/// A load beside the journal of a later save leaves that journal's segment
/// after the one it begins until the load ends. A process that stops before
/// that, at any byte of the header it writes, leaves a directory that opens
/// with every record and with the same warning, by a load that repairs as by
/// one that does not. Once the load ends, the journal holds the directory's
/// own segment alone, and the next load warns of nothing.
#[test]
fn a_load_that_stops_beside_the_journal_of_a_later_save_warns_again() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("put-back.zdb");
        let dir = path.to_str().unwrap();
        beside_a_later_save(&temp, &path);
        let open = || {
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), 3);
            assert!(opened.contains("r0") && opened.contains("r2"));
            (opened, report)
        };
        let (first, report) = open();
        let warning = one_warning(&report, dir);
        drop(first);
        let left = Segments::of(&path);
        assert_eq!(left.numbers, [5, 8]);
        for length in 0..=SEGMENT_HEADER_BYTES {
            put_back(&path, &left);
            std::fs::write(&left.files[0], &left.bytes[0][..length]).unwrap();
            let (opened, report) = open();
            assert_eq!(one_warning(&report, dir), warning, "at {length} bytes");
            drop(opened);
            assert_eq!(Segments::of(&path).bytes, left.bytes, "at {length} bytes");
        }
        // It comes before any other of the journal's.
        let storage = FsStorage::at(&path).unwrap();
        let other = storage.legacy_journal_path();
        std::fs::write(other, [7; 100]).unwrap();
        let (_, report) = open();
        let warnings = report.journal_warnings(dir);
        assert_eq!((warnings.len(), &warnings[0]), (2, &warning));
        std::fs::remove_file(other).unwrap();

        let (opened, _) = open();
        opened.end_load().unwrap();
        assert_eq!(Segments::of(&path).numbers, [5]);
        opened.end_load().unwrap();
        add(&opened, 5..6);
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 4);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        let journal = journal_path(&path).unwrap();
        assert!(!journal.join("quarantine").exists());
    }
}

/// Where the segment of the later save stays after the load, the collection
/// takes records beside it, and each load gives them back. The load warns
/// with the sequence the collection holds until that is the later save's.
#[test]
fn records_beside_the_segment_of_a_later_save_are_replayed() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("put-back.zdb");
        let dir = path.to_str().unwrap();
        beside_a_later_save(&temp, &path);
        let mut held = 3;
        for (kept, noted) in [(4, true), (6, true), (8, false)] {
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), held);
            if noted {
                let warning = one_warning(&report, dir);
                let named = format!("The directory {dir} holds the changes up to sequence {kept},");
                assert!(warning.starts_with(&named), "{warning}");
                assert!(
                    warning.contains(" a later save, at sequence 7, "),
                    "{warning}"
                );
            } else {
                assert!(report.notes.is_empty(), "{:?}", report.notes);
            }
            add(&opened, held + 10..held + 11);
            held += 1;
            drop(opened);
            assert_eq!(Segments::of(&path).numbers, [5, 8]);
        }
        let (opened, _) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), held);
        opened.checkpoint().unwrap();
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), held);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        assert_eq!(Segments::of(&path).numbers, [11]);
    }
}

/// A checkpoint whose segment comes before the one of the later save deletes
/// that one, so the journal then holds the segment of the checkpoint alone.
#[test]
fn a_checkpoint_deletes_the_segment_of_a_later_save_that_the_load_left() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("put-back.zdb");
        let dir = path.to_str().unwrap();
        beside_a_later_save(&temp, &path);
        let (opened, _) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(Segments::of(&path).numbers, [5, 8]);
        add(&opened, 3..4);
        opened.checkpoint().unwrap();
        assert_eq!(Segments::of(&path).numbers, [7]);
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 4);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
    }
}

/// A checkpoint that cannot sync the deletion of the segment of the later
/// save raises once its own save is in place, and names the directory that it
/// saved. The index takes records after it, and the next checkpoint and load
/// hold every one.
#[test]
fn a_checkpoint_that_cannot_sync_the_deletion_of_a_later_saves_segment_names_its_save() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("put-back.zdb");
        let dir = path.to_str().unwrap();
        let journal = journal_path(&path).unwrap();
        beside_a_later_save(&temp, &path);
        let (opened, _) = Collection::recover_with(dir, None, policy).unwrap();
        add(&opened, 3..4);
        directory_sync_faults::arm(&journal, 2, 1);
        let refused = opened.checkpoint().unwrap_err().to_string();
        assert!(directory_sync_faults::spent(&journal), "{refused}");
        directory_sync_faults::disarm(&journal);
        assert_eq!(Segments::of(&path).numbers, [7]);
        let named = format!(
            "Failed to sync the entries of the journal {}: ",
            journal.display()
        );
        assert!(refused.starts_with(&named), "{refused}");
        assert!(refused.ends_with(&after_a_failed_roll(&path)), "{refused}");
        add(&opened, 4..5);
        opened.checkpoint().unwrap();
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 5);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
    }
}

/// A last segment with no record that follows an earlier save than the
/// directory, being one of a copy that took more changes, is noted by each
/// load until one ends or the collection takes a record.
#[test]
fn the_last_segment_of_an_earlier_save_is_noted_until_the_load_ends() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("saved-again.zdb");
        let dir = path.to_str().unwrap();
        let collection = journaled(&path);
        add(&collection, 0..3);
        let other = copy_journaled(&path, "other.zdb");
        collection.checkpoint().unwrap();
        drop(collection);
        zeusdb_vector_core::set_segment_roll_bytes(1);
        let taking = Collection::recover_with(other.to_str().unwrap(), None, policy);
        add(&taking.unwrap().0, 3..5);
        zeusdb_vector_core::set_segment_roll_bytes(0);
        let mut left = Segments::of(&other);
        let last = left.numbers.len() - 1;
        assert_eq!(left.bytes[last].len(), SEGMENT_HEADER_BYTES);
        let [own] = Segments::of(&path).files.try_into().unwrap();
        std::fs::remove_file(own).unwrap();
        let file = left.files.remove(last);
        let journal = journal_path(&path).unwrap();
        let name = Path::new(&file).file_name().unwrap();
        std::fs::write(journal.join(name), &left.bytes[last]).unwrap();

        let journal = journal.display().to_string();
        for _ in 0..2 {
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), 3);
            assert_eq!(report.notes, [Note::JournalEarlier(journal.clone())]);
        }
        let (opened, _) = Collection::recover_with(dir, None, policy).unwrap();
        add(&opened, 5..6);
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 4);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        opened.end_load().unwrap();
        assert_eq!(Segments::of(&path).numbers.len(), 1);
    }
}

/// A last segment with no record whose number is past the one that its own
/// save began shows that records lay between the two. Beside a directory of an
/// earlier save at the same sequence the load notes it, and beside its own
/// directory the load is refused.
#[test]
fn an_empty_last_segment_with_records_missing_before_it_is_noted_or_refused() {
    for policy in loads() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("gap.zdb");
        let dir = path.to_str().unwrap();
        zeusdb_vector_core::set_segment_roll_bytes(1);
        let collection = journaled(&path);
        add(&collection, 0..3);
        collection.checkpoint().unwrap();
        let (earlier, later) = (temp.at("earlier.zdb"), temp.at("later.zdb"));
        copy_tree(&path, &earlier);
        collection.checkpoint().unwrap();
        add(&collection, 3..5);
        drop(collection);
        zeusdb_vector_core::set_segment_roll_bytes(0);
        let whole = Segments::of(&path);
        assert_eq!(whole.numbers, [5, 8]);
        assert_eq!(whole.bytes[1].len(), SEGMENT_HEADER_BYTES);
        std::fs::remove_file(&whole.files[0]).unwrap();

        match Collection::recover_with(dir, None, policy) {
            Err(Error::JournalStartsAfterCheckpoint {
                first, checkpoint, ..
            }) => assert_eq!((first, checkpoint), (8, 4)),
            other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
        }
        assert_eq!(Segments::of(&path).bytes, whole.bytes[1..]);

        std::fs::rename(&path, &later).unwrap();
        std::fs::rename(&earlier, &path).unwrap();
        let journal = journal_path(&path).unwrap().display().to_string();
        for _ in 0..2 {
            let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert_eq!(opened.len(), 3);
            let note = Note::JournalLater {
                journal: journal.clone(),
                kept: 4,
                later: 4,
            };
            assert_eq!(report.notes, [note]);
        }
        let (opened, _) = Collection::recover_with(dir, None, policy).unwrap();
        add(&opened, 5..6);
        drop(opened);
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), 4);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
        drop(opened);
        std::fs::remove_dir_all(&path).unwrap();
        std::fs::rename(&later, &path).unwrap();
        restore_segments(&path, &whole);
        let (opened, _) = recover(&path).unwrap();
        assert_eq!(opened.len(), 5);
    }
}

/// A directory put back beside the journal of a later save, whose first
/// record does not read, is refused by a load and by a repair, where a change
/// lies between the two saves and where none does, and the journal stays as
/// it was. A load of the checkpoint alone opens what the directory holds. A
/// repair of the directory of the later save sets that record and every one
/// after it aside once that directory is back.
#[test]
fn a_journal_of_a_later_save_that_does_not_read_is_refused_and_kept() {
    for changed in [true, false] {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("put-back.zdb");
        let dir = path.to_str().unwrap();
        let collection = journaled(&path);
        add(&collection, 0..3);
        collection.checkpoint().unwrap();
        let (earlier, later) = (temp.at("earlier.zdb"), temp.at("later.zdb"));
        copy_tree(&path, &earlier);
        if changed {
            add(&collection, 3..5);
        }
        collection.checkpoint().unwrap();
        add(&collection, 5..6);
        add(&collection, 6..8);
        drop(collection);
        std::fs::rename(&path, &later).unwrap();
        std::fs::rename(&earlier, &path).unwrap();
        let mut journal = Segments::of(&path);
        let (first, reached) = if changed { (8, 7) } else { (5, 4) };
        assert_eq!(journal.numbers, [first]);
        journal.bytes[0][SEGMENT_HEADER_BYTES + 20] ^= 0xFF;
        std::fs::write(&journal.files[0], &journal.bytes[0]).unwrap();

        for policy in loads() {
            match Collection::recover_with(dir, None, policy) {
                Err(Error::JournalNotThisCheckpoint { file, detail }) => {
                    assert_eq!(file, journal.files[0]);
                    let named = format!("follows the checkpoint at sequence {reached} ");
                    assert!(detail.starts_with(&named), "{detail}");
                    let record = format!("holds record {first} at byte 128, which does not read");
                    assert!(detail.contains(&record), "{detail}");
                }
                other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
            }
            assert_eq!(Segments::of(&path).bytes, journal.bytes);
        }
        let opened = Collection::load_checkpoint_only(dir, None).unwrap();
        assert_eq!(opened.len(), 3);
        drop(opened);
        assert_eq!(Segments::of(&path).bytes, journal.bytes);

        std::fs::remove_dir_all(&path).unwrap();
        std::fs::rename(&later, &path).unwrap();
        let [_, repair] = loads();
        let (opened, report) = Collection::recover_with(dir, None, repair).unwrap();
        assert_eq!(opened.len(), if changed { 5 } else { 3 });
        assert_eq!(report.repair.unwrap().discarded_from, Some(first));
    }
}

/// A journal whose segments after the checkpoint do not begin at the
/// sequence after its own is refused, and so is one with a segment missing
/// between two, because the records between are in neither. The refusal of
/// the missing segment carries the cut a repair makes there.
#[test]
fn a_journal_missing_a_segment_is_refused() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("gap.zdb");
    zeusdb_vector_core::set_segment_roll_bytes(256);
    let collection = journaled(&path);
    zeusdb_vector_core::set_segment_roll_bytes(0);
    for i in 0..4 {
        add(&collection, i..i + 1);
    }
    drop(collection);
    let segments = Segments::of(&path);
    assert!(segments.numbers.len() >= 3, "{:?}", segments.numbers);

    // The second segment gone, between the first and the third.
    std::fs::remove_file(&segments.files[1]).unwrap();
    match recover(&path) {
        Err(Error::JournalRepairable { refusal, .. }) => assert!(
            matches!(*refusal, Error::JournalSegmentsInvalid { .. }),
            "{refusal:?}"
        ),
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    // The first gone, so the journal begins above the checkpoint.
    std::fs::remove_file(&segments.files[0]).unwrap();
    match recover(&path) {
        Err(Error::JournalStartsAfterCheckpoint {
            first, checkpoint, ..
        }) => {
            assert_eq!(first, segments.numbers[2]);
            assert_eq!(checkpoint, 0);
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// A record that changed after it was written, with records after it, is
/// refused rather than skipped.
#[test]
fn a_corrupt_middle_refuses_the_open() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("corrupt.zdb");
    let collection = journaled(&path);
    add(&collection, 0..5);
    add(&collection, 5..10);
    drop(collection);

    let segments = Segments::of(&path);
    let (at, sequence) = {
        let contents = segments.read(&expected_of(&path)).unwrap();
        assert_eq!(contents.records.len(), 10);
        // One byte inside the third record's payload, which has seven
        // records after it to prove it landed.
        let victim = contents.records[2].record;
        (
            victim.offset as usize + zeusdb_vector_core::JOURNAL_RECORD_HEADER_BYTES + 4,
            victim.sequence,
        )
    };
    let mut bytes = segments.bytes[0].clone();
    bytes[at] ^= 0x5a;
    std::fs::write(&segments.files[0], &bytes).unwrap();

    match recover(&path) {
        Err(Error::JournalCorrupt {
            sequence: named, ..
        }) => assert_eq!(named, sequence),
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// An insert naming an internal id two above the one the collection would
/// issue, appended by hand.
fn insert_out_of_turn(internal_id: u64) -> Operation {
    Operation::Insert {
        id: "intruder".to_string(),
        internal_id,
        level: 0,
        vector: vec![0.5, 0.5],
        metadata: serde_json::Map::new(),
        sparse: None,
    }
}

/// A record that will not apply refuses the open, naming its sequence and
/// the cut a repair makes at its call, and nothing from it on is applied.
#[test]
fn a_record_that_does_not_belong_refuses_the_open_naming_its_sequence() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("mismatch.zdb");
    let collection = journaled(&path);
    add(&collection, 0..6);
    drop(collection);

    append_by_hand(&path, &[insert_out_of_turn(9)]);
    match recover(&path) {
        Err(Error::JournalRepairable {
            refusal,
            cut_sequence,
            ..
        }) => {
            let Error::JournalReplayFailed {
                sequence, detail, ..
            } = refusal.as_ref()
            else {
                panic!("expected a refusal to replay, got {refusal:?}");
            };
            assert_eq!(*sequence, 8, "six inserts and a commit before it");
            assert!(detail.contains("internal id"), "{detail}");
            assert_eq!(cut_sequence, 8, "a repair cuts at the record's call");
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// A refusal to replay says each sentence once: what refused the record, as
/// whole sentences each ending in a full stop, and then what was applied. A
/// record that does not belong gives its first sentence alone, and words that
/// end without a full stop are given one. A plain load's refusal is that
/// refusal and then the repair's sentence.
#[test]
fn a_refusal_to_replay_says_each_sentence_once() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("sentences.zdb");
    let collection = journaled(&path);
    add(&collection, 0..6);
    drop(collection);
    append_by_hand(&path, &[insert_out_of_turn(9)]);
    let (mismatch, whole) = match recover(&path) {
        Err(error @ Error::JournalRepairable { .. }) => {
            let Error::JournalRepairable { refusal, .. } = &error else {
                unreachable!()
            };
            assert!(
                matches!(**refusal, Error::JournalReplayFailed { .. }),
                "{refusal:?}"
            );
            (refusal.to_string(), error.to_string())
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    };
    assert!(
        whole.starts_with(&mismatch)
            && whole[mismatch.len()..].starts_with(
                " Restore the journal from a copy, or load the directory with repair=True, "
            ),
        "{whole}"
    );
    assert_eq!(whole.matches("Nothing from").count(), 1, "{whole}");
    let unpunctuated = Error::JournalReplayFailed {
        file: "00000000000000000001.zdbseg".to_string(),
        sequence: 4,
        detail: Error::Engine("PQ not available".to_string()).replay_detail(),
    }
    .to_string();
    let last = " Nothing from that record on was applied and the directory was not opened.";
    for message in [&mismatch, &unpunctuated] {
        assert_eq!(message.matches("Nothing from").count(), 1, "{message}");
        assert!(message.ends_with(last), "{message}");
        assert!(
            message[..message.len() - last.len()].ends_with('.'),
            "{message}"
        );
        assert!(!message.contains(".."), "{message}");
    }
    assert!(
        mismatch.contains("do not belong together: the record names internal id 9"),
        "{mismatch}"
    );
    assert!(
        mismatch.contains("00000000000000000001.zdbseg"),
        "the refusal names the segment: {mismatch}"
    );
    assert!(
        unpunctuated.contains("could not be applied: PQ not available. Nothing from that"),
        "{unpunctuated}"
    );
}

/// A commit or an abort record reaching `apply` is refused, since the reader
/// settles a call by them and hands none of them on.
#[test]
fn a_framing_record_does_not_apply() {
    let collection = Collection::build(declaration(), None);
    for operation in [
        Operation::Commit { first: 1 },
        Operation::Abort {
            first: 1,
            reason: zeusdb_vector_core::AbortReason::SyncFailed,
        },
    ] {
        for applied in [
            collection.apply(operation.clone()),
            collection.apply_withdrawn(operation),
        ] {
            assert!(
                matches!(applied, Err(Error::JournalReplayMismatch { .. })),
                "{applied:?}"
            );
        }
    }
}

// ============================================================================
// THE LAST INTERNAL ID
// ============================================================================

/// A journaled collection that has issued its last internal id refuses the
/// next record before the journal holds it, so its directory opens with
/// what it held and refuses the same record again. `clear` starts the ids
/// again from 1, and the directory opens after that too.
#[test]
fn a_journaled_collection_at_its_last_internal_id_refuses_an_add_and_still_opens() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("last.zdb");
    let mut collection = Collection::build(declaration(), None);
    add(&collection, 0..3);
    collection.set_counters(MAX_INTERNAL_ID, 3);
    collection
        .journal_to(path.to_str().unwrap(), Durability::default())
        .unwrap();
    let journal = Segments::of(&path).bytes;

    let refused = |collection: &Collection, record: ParsedRecord, overwrite: bool| {
        let added = collection.add_records(vec![record], vec![], overwrite);
        assert_eq!(added.total_errors, 1);
        assert!(
            added.errors[0].contains("has issued its last internal id, 4294967294"),
            "{}",
            added.errors[0]
        );
    };
    refused(&collection, record(3), false);
    refused(&collection, record(0), true);
    assert_eq!(
        Segments::of(&path).bytes,
        journal,
        "nothing reached the journal"
    );
    assert_eq!(collection.id_counter(), MAX_INTERNAL_ID);
    assert!(collection.contains("r0"));

    // A removal still records and replays.
    collection.remove_points(&["r1".to_string()]).unwrap();
    let before = ids(&collection);
    drop(collection);

    let (recovered, report) = recover(&path).unwrap();
    assert_eq!(report.replayed, 1, "the removal alone");
    assert_eq!(ids(&recovered), before);
    assert_eq!(recovered.id_counter(), MAX_INTERNAL_ID);
    refused(&recovered, record(3), false);

    // clear() starts the ids again, and what follows it replays.
    recovered.clear().unwrap();
    add(&recovered, 10..12);
    let after = vec![("r10".to_string(), 1), ("r11".to_string(), 2)];
    assert_eq!(ids(&recovered), after);
    drop(recovered);
    let (again, report) = recover(&path).unwrap();
    assert_eq!(report.replayed, 4, "the removal, the clear and two inserts");
    assert_eq!(ids(&again), after);
    assert_eq!(again.id_counter(), 2);
}

// ============================================================================
// THE FORMAT MAJOR
// ============================================================================

/// A manifest below the third major that names a journal is a directory
/// nothing wrote, and is refused rather than read.
#[test]
fn a_manifest_below_the_third_major_that_names_a_journal_is_refused() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("downgraded.zdb");
    let collection = journaled(&path);
    add(&collection, 0..5);
    collection.save(path.to_str().unwrap()).unwrap();
    drop(collection);

    rewrite_manifest(&path, |m| m["format_version"] = json!("1.1.0"));
    match Collection::load(path.to_str().unwrap()) {
        Err(Error::FormatVersionJournal { format_version }) => {
            assert_eq!(format_version, "1.1.0")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    rewrite_manifest(&path, |m| m["format_version"] = json!("2.0.0"));
    assert!(matches!(
        Collection::load(path.to_str().unwrap()),
        Err(Error::FormatVersionJournal { .. })
    ));
}

/// Every major this build reads opens a directory it wrote, and a sixth is
/// refused with the majors this build reads. A label below 5.x is read from
/// a directory written again as one before format 5.0.0, and a 4.x label
/// lists the identity among its features, as a 4.x save does.
#[test]
fn every_major_up_to_the_fifth_is_read_and_a_sixth_is_not() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("majors.zdb");
    let older = temp.at("majors-before-five.zdb");
    let collection = Collection::build(declaration(), None);
    add(&collection, 0..8);
    collection.save(path.to_str().unwrap()).unwrap();
    collection.save(older.to_str().unwrap()).unwrap();
    crate::persistence::older::rewrite_before_five(&older, "3.0.0");

    // A 3.x label on a directory with no journal opens, since its four
    // binary artefacts are read in the frame wherever one is found.
    assert_eq!(Collection::load(older.to_str().unwrap()).unwrap().len(), 8);
    rewrite_manifest(&older, |m| m["format_version"] = json!("3.7.2"));
    assert!(Collection::load(older.to_str().unwrap()).is_ok());
    rewrite_manifest(&older, |m| {
        m["format_version"] = json!("4.9.0");
        m["features"]["identity"] = json!("compatible");
    });
    assert!(Collection::load(older.to_str().unwrap()).is_ok());
    rewrite_manifest(&path, |m| m["format_version"] = json!("5.3.1"));
    assert!(Collection::load(path.to_str().unwrap()).is_ok());

    rewrite_manifest(&path, |m| m["format_version"] = json!("6.0.0"));
    let message = Collection::load(path.to_str().unwrap())
        .err()
        .unwrap()
        .to_string();
    assert!(
        message.contains("format version 6.0.0 cannot be opened"),
        "{message}"
    );
    assert!(message.contains("1.x, 2.x, 3.x, 4.x and 5.x"), "{message}");
}

/// A 5.x manifest lists its features, records its identity, and records the
/// journal sequence its state holds in the identity and again in its journal
/// record, and one missing any of them, whose two sequences disagree, or that
/// lists the identity among its features, is refused.
#[test]
fn a_5x_manifest_missing_what_every_save_records_is_refused() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("required.zdb");
    let collection = journaled(&path);
    add(&collection, 0..4);
    collection.save(path.to_str().unwrap()).unwrap();
    drop(collection);
    let original = std::fs::read(path.join("manifest.json")).unwrap();
    let restore = || std::fs::write(path.join("manifest.json"), &original).unwrap();

    rewrite_manifest(&path, |m| {
        m.as_object_mut().unwrap().remove("features");
    });
    match Collection::load(path.to_str().unwrap()) {
        Err(Error::FeaturesInvalid { detail, .. }) => {
            assert!(detail.contains("carries no features record"), "{detail}")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    restore();
    rewrite_manifest(&path, |m| {
        m.as_object_mut().unwrap().remove("identity");
    });
    assert!(matches!(
        Collection::load(path.to_str().unwrap()),
        Err(Error::IdentityInvalid { .. })
    ));
    restore();
    rewrite_manifest(&path, |m| {
        m["identity"].as_object_mut().unwrap().remove("sequence");
    });
    match Collection::load(path.to_str().unwrap()) {
        Err(Error::IdentityInvalid { detail }) => {
            assert!(detail.contains("records no sequence"), "{detail}")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    restore();
    rewrite_manifest(&path, |m| m["journal"]["sequence"] = json!(2));
    match Collection::load(path.to_str().unwrap()) {
        Err(Error::JournalManifestInvalid { detail }) => {
            assert!(detail.contains("its sequence is 2"), "{detail}")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    restore();
    rewrite_manifest(&path, |m| m["features"]["identity"] = json!("compatible"));
    assert!(matches!(
        Collection::load(path.to_str().unwrap()),
        Err(Error::FeaturesInvalid { .. })
    ));
    restore();
    assert_eq!(Collection::load(path.to_str().unwrap()).unwrap().len(), 4);
}

/// A journaled collection holding a sparse space lists both among its
/// features, and recovers to the records it held.
#[test]
fn a_journaled_directory_with_a_space_lists_both_features() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("spaced.zdb");
    let declaration = declaration()
        .with_sparse("terms", SparseConfig::default())
        .unwrap();
    let collection = Collection::build(declaration, None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::default())
        .unwrap();
    let records: Vec<ParsedRecord> = (0..12usize)
        .map(|i| {
            let mut r = record(i);
            r.sparse = Some(super::SparseHalf::Vector(SparseVector {
                dims: vec![(i % 7) as u32, ((i * 3) % 11) as u32 + 11],
                values: vec![1.0, 2.0],
            }));
            r
        })
        .collect();
    let added = collection.add_records(records, vec![], false);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    collection.save(path.to_str().unwrap()).unwrap();
    let before = ids(&collection);
    drop(collection);

    assert_eq!(
        manifest(&path)["features"],
        json!({"journal": "incompatible", "sparse": "incompatible"})
    );
    let (recovered, _) = recover(&path).unwrap();
    assert_eq!(ids(&recovered), before);
}

// ============================================================================
// WHAT A RECOVERY SAYS
// ============================================================================

/// A checkpoint whose dump's topology could not be read replays onto a graph
/// built from the records, which is not the graph the crashed process held,
/// and the recovery reports it.
#[test]
fn a_checkpoint_whose_dump_was_refused_reports_the_rebuild() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("nodump.zdb");
    let collection = journaled(&path);
    add(&collection, 0..20);
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 20..25);
    let before = ids(&collection);
    drop(collection);

    super::journal_support::break_topology(&path);

    let (recovered, report) = recover(&path).unwrap();
    assert!(report.graph_rebuilt, "the dump's topology was not read");
    assert_eq!(report.replayed, 5);
    // The rebuild keeps the ids the mappings hold, so the records and the
    // ids are the checkpoint's; the graph's topology is not.
    assert_eq!(ids(&recovered), before);
}

/// The policy is the caller's and the default is the one a caller who
/// names nothing gets.
#[test]
fn the_sink_takes_the_mode_it_is_given() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("mode.zdb");
    let collection = Collection::build(declaration(), None);
    collection
        .journal_to(path.to_str().unwrap(), Durability::NoSync)
        .unwrap();
    add(&collection, 0..4);
    collection.save(path.to_str().unwrap()).unwrap();
    add(&collection, 4..8);
    let before = ids(&collection);
    drop(collection);

    let (recovered, report) =
        Collection::recover(path.to_str().unwrap(), None, Durability::NoSync).unwrap();
    assert_eq!(report.replayed, 4);
    assert_eq!(ids(&recovered), before);
    assert_eq!(
        Durability::default().commit_mode(),
        zeusdb_vector_core::CommitMode::Sync
    );
}

/// What a removal or a metadata change can reach: each record's id and
/// metadata, and the metadata of the collection.
fn reached(collection: &Collection) -> String {
    let named = ids(collection).into_iter().map(|(id, _)| id).collect();
    let records: Vec<_> = collection
        .records(named, false, true)
        .unwrap()
        .into_iter()
        .map(|record| (record.id, BTreeMap::from_iter(record.metadata)))
        .collect();
    format!("{records:?} {:?}", collection.all_metadata())
}

/// A removal or a metadata change whose record is one byte past the ceiling
/// is refused, and changes nothing in the collection, in its journal or at
/// the next load. The same call one byte shorter goes in after it and comes
/// back at the next load. A collection with no journal takes the longer one.
#[test]
fn a_removal_or_a_metadata_change_past_the_ceiling_is_refused_and_changes_nothing() {
    // Nine ids of two bytes and one of two or three, `over` bytes past the
    // ceiling, as each call names them.
    fn numbers(over: usize) -> Vec<usize> {
        (0..9).chain([9 + over]).collect()
    }
    fn named(over: usize) -> Vec<String> {
        let name = |i| format!("r{i}");
        numbers(over).into_iter().map(name).collect()
    }
    type Call = fn(&Collection, usize) -> Result<(), Error>;
    let removals: [Call; 3] = [
        |index, over| index.remove_points(&named(over)).map(|_| ()),
        |index, over| index.delete_ids(&named(over)).map(|_| ()),
        |index, over| {
            let conditions = json!({"i": {"in": numbers(over)}});
            let conditions = serde_json::from_value(conditions).unwrap();
            let filter = zeusdb_vector_core::compile_filter(&conditions).unwrap();
            index.remove_where(&filter).map(|_| ())
        },
    ];
    let changes: [Call; 2] = [
        |index, over| {
            let metadata = HashMap::from([("cat".to_string(), json!("x".repeat(44 + over)))]);
            index.update_metadata("r0", metadata).map(|_| ())
        },
        |index, over| {
            index.add_metadata(HashMap::from([("note".to_string(), "x".repeat(48 + over))]))
        },
    ];
    let removal = "The IDs of the records to remove encode to 65 bytes and the journal's record \
                   ceiling is 64 bytes. Nothing was removed. Remove the records in several calls.";
    let change = "The metadata encodes to 65 bytes and the journal's record ceiling is 64 bytes. \
                  Nothing was changed. Reduce the metadata.";
    let calls = removals.map(|call| (call, removal));
    let calls = calls.into_iter().chain(changes.map(|call| (call, change)));
    for (n, (call, words)) in calls.enumerate() {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("docs.zdb");
        let collection = journaled(&path);
        add(&collection, 0..12);
        let plain = Collection::build(declaration(), None);
        add(&plain, 0..12);
        let before = reached(&collection);
        let journal = Segments::of(&path).bytes;
        let _lowered = LoweredPayload::to(64);

        let refusal = call(&collection, 1).unwrap_err();
        assert_eq!(refusal.exception().name(), "ValueError", "call {n}");
        assert_eq!(refusal.to_string(), words, "call {n}");
        assert_eq!(reached(&collection), before, "call {n}");
        assert_eq!(Segments::of(&path).bytes, journal, "call {n}");
        let copy = copy_journaled(&path, "copy.zdb");
        assert_eq!(reached(&recover(&copy).unwrap().0), before, "call {n}");

        call(&collection, 0).unwrap();
        let after = reached(&collection);
        assert_ne!(after, before, "call {n}");
        drop(collection);
        assert_eq!(reached(&recover(&path).unwrap().0), after, "call {n}");

        call(&plain, 1).unwrap();
        assert_ne!(reached(&plain), before, "call {n}");
    }
}

/// A text with a term whose record is past the ceiling is refused, in words
/// that say what to do, and the records around it go in and come back at the
/// next load. A collection with no journal takes the term.
#[test]
fn a_term_past_the_ceiling_is_refused_and_the_records_around_it_are_added() {
    let build = || {
        let declaration = declaration()
            .with_text("text", SparseConfig::default(), Arc::new(SimpleTokenizer))
            .unwrap();
        Collection::build(declaration, None)
    };
    let long = "x".repeat(400);
    let texts = [(0, "alpha"), (1, long.as_str()), (2, "beta")];
    let add = |collection: &Collection| {
        let records = texts.map(|(i, text)| ParsedRecord {
            sparse: Some(SparseHalf::Terms(collection.tokenize(text).unwrap())),
            ..record(i)
        });
        collection.add_records(records.into(), vec![], false)
    };
    let temp = TempDir::new("journal-tests");
    let path = temp.at("docs.zdb");
    let collection = build();
    collection
        .journal_to(path.to_str().unwrap(), Durability::default())
        .unwrap();
    let added = {
        let _lowered = LoweredPayload::to(300);
        add(&collection)
    };
    assert_eq!(added.inserted, ["r0", "r2"]);
    // The term and the four bytes before it.
    assert_eq!(
        added.errors,
        [
            "Vector r1: ValueError: A term of the text encodes to 404 bytes and the journal's \
          record ceiling is 300 bytes. The record was not added. Shorten that term."
        ]
    );
    let before = ids(&collection);
    drop(collection);
    assert_eq!(ids(&recover(&path).unwrap().0), before);

    let plain = build();
    let _lowered = LoweredPayload::to(300);
    assert_eq!(add(&plain).inserted, ["r0", "r1", "r2"]);
}

/// A folder under the name of segment `number` in the journal beside `path`,
/// where that segment cannot be created. A journal counts files alone, so the
/// folder stands in the way of nothing else.
fn in_the_way_of(path: &Path, number: u64) -> PathBuf {
    let folder = journal_path(path)
        .unwrap()
        .join(format!("{number:020}.zdbseg"));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// A collection of three records that `call` saved into `path` and whose
/// journal then could not create its next segment, with the folder in that
/// segment's way. Holds the refusal to its words: the creation that failed,
/// the directory the index is saved in, and the checkpoint that comes next.
fn saved_and_not_rolled(path: &Path, call: &str) -> (Collection, PathBuf) {
    let dir = path.to_str().unwrap();
    let collection = Collection::build(declaration(), None);
    let next = if call == "journal_to()" {
        1
    } else {
        collection.journal_to(dir, Durability::default()).unwrap();
        5
    };
    add(&collection, 0..3);
    let folder = in_the_way_of(path, next);
    let called = match call {
        "journal_to()" => collection.journal_to(dir, Durability::default()),
        "checkpoint()" => collection.checkpoint(),
        "save()" => collection.save(dir),
        other => panic!("{other} saves nothing"),
    };
    let refusal = called.expect_err("the segment cannot be created");
    assert_eq!(refusal.exception().name(), "RuntimeError", "{call}");
    let words = refusal.to_string();
    let begins = format!("Failed to create the journal {}: ", folder.display());
    assert!(words.starts_with(&begins), "{call}: {words}");
    let ends = format!(").{}", after_a_failed_roll(path));
    assert!(words.ends_with(&ends), "{call}: {words}");
    assert_eq!(manifest(path)["journal"]["sequence"], json!(next - 1));
    (collection, folder)
}

/// `journal_to` whose save is in place and whose journal cannot create its
/// first segment names the directory the index is saved in, the journal and
/// `checkpoint()`.
#[test]
fn journal_to_that_cannot_create_its_first_segment_names_the_saved_index_and_checkpoint() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("docs.zdb");
    let (collection, _) = saved_and_not_rolled(&path, "journal_to()");
    assert!(collection.journal_status().is_some(), "it has a journal");
}

/// A checkpoint whose directory is in place and whose journal cannot create
/// the segment that follows it names both and `checkpoint()`.
#[test]
fn a_checkpoint_that_cannot_create_its_segment_names_the_saved_index_and_checkpoint() {
    let temp = TempDir::new("journal-tests");
    saved_and_not_rolled(&temp.at("docs.zdb"), "checkpoint()");
}

/// A save into the directory the journal sits beside is a checkpoint, and it
/// names the same where its journal cannot create the segment that follows.
#[test]
fn a_save_that_cannot_create_its_segment_names_the_saved_index_and_checkpoint() {
    let temp = TempDir::new("journal-tests");
    saved_and_not_rolled(&temp.at("docs.zdb"), "save()");
}

/// The checkpoint that a save names where its journal did not roll puts the
/// journal right once the cause is gone, whichever call saved. Every change
/// before it is refused, the next one after it is recorded, and a load holds
/// every record.
#[test]
fn a_checkpoint_after_a_journal_that_did_not_roll_lets_the_next_change_be_recorded() {
    for call in ["journal_to()", "checkpoint()", "save()"] {
        let temp = TempDir::new("journal-tests");
        let path = temp.at("docs.zdb");
        let (collection, folder) = saved_and_not_rolled(&path, call);
        let refuses = |when: &str| {
            let added = collection.add_records(vec![record(3)], vec![], false);
            assert_eq!(added.total_errors, 1, "{call}: a change {when}");
        };
        refuses("beside the cause");
        std::fs::remove_dir(&folder).unwrap();
        refuses("before the checkpoint");
        collection.checkpoint().unwrap();
        add(&collection, 3..5);
        let before = ids(&collection);
        drop(collection);
        let (recovered, report) = recover(&path).unwrap();
        assert_eq!(report.replayed, 2, "{call}");
        assert_eq!(ids(&recovered), before, "{call}");
        assert_eq!(recovered.len(), 5, "{call}");
    }
}

/// A repair takes a checkpoint inside its load. Where that checkpoint cannot
/// create its segment, the load raises the creation's refusal alone, since it
/// returns no collection to call `checkpoint()` on. The next load holds what
/// the repair kept.
#[test]
fn a_repair_that_cannot_create_its_segment_raises_the_creation_alone() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("docs.zdb");
    let collection = journaled(&path);
    for i in 0..3 {
        add(&collection, i..i + 1);
    }
    drop(collection);
    // The second call's insert, at sequence 3, so a repair keeps the first
    // call and its checkpoint is at sequence 2.
    let segments = Segments::of(&path);
    let contents = segments.read(&expected_of(&path)).unwrap();
    let second = contents
        .records
        .iter()
        .find(|live| live.record.sequence == 3)
        .unwrap();
    let mut bytes = segments.bytes[0].clone();
    bytes[second.record.offset as usize + 20] ^= 0xFF;
    std::fs::write(&segments.files[0], bytes).unwrap();
    let folder = in_the_way_of(&path, 3);
    let [_, repair] = loads();
    let refusal = Collection::recover_with(path.to_str().unwrap(), None, repair)
        .map(|_| ())
        .expect_err("the segment cannot be created");
    let words = refusal.to_string();
    let begins = format!("Failed to create the journal {}: ", folder.display());
    assert!(words.starts_with(&begins), "{words}");
    assert!(!words.contains("checkpoint()"), "{words}");
    std::fs::remove_dir(&folder).unwrap();
    let (recovered, _) = recover(&path).unwrap();
    assert_eq!(ids(&recovered), [("r0".to_string(), 1)]);
    add(&recovered, 1..2);
}

/// A collection is journaled once, and the second call names the journal it
/// has and the two calls that write the collection, and writes nothing, its
/// lock file among it.
#[test]
fn a_collection_that_already_has_a_journal_is_not_journaled_again() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("once.zdb");
    let second = temp.at("twice.zdb");
    let collection = journaled(&path);
    add(&collection, 0..4);
    let message = collection
        .journal_to(second.to_str().unwrap(), Durability::default())
        .err()
        .unwrap()
        .to_string();
    assert_eq!(
        message,
        format!(
            "This index already has a journal at {}, so journal_to() does not open a second one. \
             Call checkpoint() to save the index, or backup() to write a copy into another \
             directory.",
            journal_path(&path).unwrap().display()
        )
    );
    assert!(!second.exists(), "nothing was written");
    assert!(!journal_path(&second).unwrap().exists());
    assert!(!temp.at("twice.zdb.zdblock").exists());
    // And the first journal still takes records.
    add(&collection, 4..8);
    collection.save(path.to_str().unwrap()).unwrap();
    assert_eq!(collection.journal_sequence(), 10);
}

/// A journal opened beside a journal that holds a segment, here another
/// collection's holding records past its checkpoint, or beside a journal of
/// format version 1, is refused, and nothing is written, the lock file among
/// it. The directory that names its journal recovers every record that
/// journal holds, and the one that names none is journaled once the journal
/// beside it is moved away, as the refusal says. A journal's directory that
/// holds no segment, which a call killed before its save leaves, holds no
/// record, and the call takes it.
#[test]
fn a_journal_beside_a_journal_that_holds_a_segment_is_refused_and_writes_nothing() {
    let temp = TempDir::new("journal-tests");
    let theirs = temp.at("theirs.zdb");
    let collection = journaled(&theirs);
    add(&collection, 0..5);
    drop(collection);
    let legacy = temp.at("legacy.zdb");
    let plain = Collection::build(declaration(), None);
    add(&plain, 0..3);
    plain.save(legacy.to_str().unwrap()).unwrap();
    std::fs::write(
        FsStorage::at(&legacy).unwrap().legacy_journal_path(),
        b"a journal",
    )
    .unwrap();

    let ours = Collection::build(declaration(), None);
    add(&ours, 10..12);
    for target in [&theirs, &legacy] {
        let before = files_under(&[&temp.0]);
        let message = ours
            .journal_to(target.to_str().unwrap(), Durability::default())
            .err()
            .unwrap_or_else(|| panic!("{} was journaled", target.display()))
            .to_string();
        assert!(message.starts_with("A journal sits beside"), "{message}");
        assert!(
            message.ends_with(
                "Load the directory to carry its journal on, if the directory names that journal. \
                 Otherwise, journal into another path. If no index uses that journal and you do \
                 not need its changes, move it away first."
            ),
            "{message}"
        );
        assert_eq!(
            files_under(&[&temp.0]),
            before,
            "{}: nothing was written, the lock file among it",
            target.display()
        );
    }
    assert!(ours.journal_status().is_none());
    let (recovered, _) = recover(&theirs).unwrap();
    assert_eq!(ids(&recovered).len(), 5);
    drop(recovered);
    let beside = FsStorage::at(&legacy).unwrap();
    std::fs::rename(beside.legacy_journal_path(), temp.at("moved")).unwrap();
    plain
        .journal_to(legacy.to_str().unwrap(), Durability::default())
        .unwrap();
    drop(plain);
    assert_eq!(ids(&recover(&legacy).unwrap().0).len(), 3);

    let emptied = temp.at("emptied.zdb");
    std::fs::create_dir(journal_path(&emptied).unwrap()).unwrap();
    ours.journal_to(emptied.to_str().unwrap(), Durability::default())
        .unwrap();
    add(&ours, 12..14);
    drop(ours);
    let (recovered, _) = recover(&emptied).unwrap();
    assert_eq!(ids(&recovered).len(), 4);
}

/// A save by a collection that does not record to the journal beside its
/// target is refused where that journal holds a segment or is one of format
/// version 1, and nothing is written, the lock file among it. The collection
/// is one whose checkpoint alone was opened from the target, one read from a
/// medium it cannot write, or one of its own. The target is a directory in
/// place, one a save left aside, or a path no directory stands at. The
/// collection saves into another path, and the directory recovers every
/// record its journal holds. A journal's directory that holds no segment
/// holds no record, and a save replaces the directory beside it.
#[test]
fn a_save_beside_a_journal_it_does_not_record_to_is_refused_and_writes_nothing() {
    let temp = TempDir::new("journal-tests");
    let own = temp.at("own.zdb");
    let collection = journaled(&own);
    add(&collection, 0..3);
    collection.checkpoint().unwrap();
    add(&collection, 3..5);
    drop(collection);
    let aside = copy_journaled(&own, "aside.zdb");
    std::fs::rename(&aside, temp.at("aside.zdb.zdbold")).unwrap();
    let alone = copy_journaled(&own, "alone.zdb");
    std::fs::remove_dir_all(&alone).unwrap();
    let legacy = temp.at("legacy.zdb");
    std::fs::write(
        FsStorage::at(&legacy).unwrap().legacy_journal_path(),
        b"a journal",
    )
    .unwrap();

    let checkpoint = Collection::load_checkpoint_only(own.to_str().unwrap(), None).unwrap();
    let medium = copy_journaled(&own, "medium.zdb");
    let (read_only, _) = crate::persistence::load_from(
        &RefusingStorage::at(&medium, std::io::ErrorKind::PermissionDenied),
        medium.to_str().unwrap(),
        None,
        JournalPolicy::Replay(Durability::default()),
    )
    .unwrap();
    let plain = Collection::build(declaration(), None);
    add(&plain, 10..12);
    let before = files_under(&[&temp.0]);
    for collection in [&checkpoint, &read_only, &plain] {
        for target in [&own, &aside, &alone, &legacy] {
            let target = target.to_str().unwrap();
            let refusal = match collection.save(target) {
                Err(refusal @ Error::SaveTargetJournaled { .. }) => refusal.to_string(),
                other => panic!("{target}: expected a refusal, got {other:?}"),
            };
            assert!(
                refusal.starts_with(&format!("A journal sits beside {target} at {target}.zdb")),
                "{refusal}"
            );
            assert!(
                refusal.ends_with(
                    "so nothing was written. Save into another path. If no index uses that \
                     journal and you do not need its changes, move it away first."
                ),
                "{refusal}"
            );
            assert_eq!(
                files_under(&[&temp.0]),
                before,
                "{target}: nothing was written, the lock file among it"
            );
        }
    }

    let copy = temp.at("copy.zdb");
    checkpoint.save(copy.to_str().unwrap()).unwrap();
    assert_eq!(recover(&copy).unwrap().0.len(), 3);
    for target in [&own, &aside] {
        assert_eq!(recover(target).unwrap().0.len(), 5);
    }

    let emptied = temp.at("emptied.zdb");
    without_its_segment(&emptied, true);
    let last = Collection::load_checkpoint_only(emptied.to_str().unwrap(), None).unwrap();
    add(&last, 5..7);
    last.save(emptied.to_str().unwrap()).unwrap();
    assert!(manifest(&emptied).get("journal").is_none());
    assert_eq!(ids(&recover(&emptied).unwrap().0), ids(&last));
}

/// A directory whose manifest names no journal opens as its save left it
/// where a journal sits beside it, at format 5.0.0 as below it, and the load
/// leaves that journal as it was. It notes one that holds a segment and one
/// of format version 1. It notes none where the journal's directory holds no
/// segment, and none where the caller asks for the checkpoint alone.
#[test]
fn a_journal_beside_a_directory_that_names_none_is_noted_and_left() {
    let temp = TempDir::new("journal-tests");
    let theirs = temp.at("theirs.zdb");
    let collection = journaled(&theirs);
    add(&collection, 10..12);
    drop(collection);
    for format in ["5.0.0", "4.0.0"] {
        let path = temp.at(&format!("names-none-{format}.zdb"));
        let dir = path.to_str().unwrap();
        let plain = Collection::build(declaration(), None);
        add(&plain, 0..3);
        plain.save(dir).unwrap();
        if format == "4.0.0" {
            crate::persistence::older::rewrite_before_five(&path, format);
        }
        let storage = FsStorage::at(&path).unwrap();
        let (segments, file) = (storage.journal_path(), storage.legacy_journal_path());

        std::fs::create_dir(segments).unwrap();
        let (_, report) = recover(&path).unwrap();
        assert!(report.notes.is_empty(), "{format}: {:?}", report.notes);

        for journal in [segments, file] {
            if journal == segments {
                copy_tree(&journal_path(&theirs).unwrap(), segments);
            } else {
                std::fs::remove_dir_all(segments).unwrap();
                std::fs::write(file, b"a journal").unwrap();
            }
            let before = files_under(&[&temp.0]);
            let journal = journal.display().to_string();
            for policy in loads() {
                let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
                assert_eq!(opened.len(), 3);
                assert_eq!(report.notes, [Note::JournalBeside(journal.clone())]);
                let warning = one_warning(&report, dir);
                let named = format!(
                    "The directory {dir} was saved without a journal, and a journal sits beside \
                     it at {journal}. The index holds what that save wrote and nothing from the \
                     journal."
                );
                assert!(warning.starts_with(&named), "{warning}");
            }
            let checkpoint = JournalPolicy::CheckpointOnly;
            let (_, report) = Collection::recover_with(dir, None, checkpoint).unwrap();
            assert!(report.notes.is_empty(), "{format}: {:?}", report.notes);
            assert_eq!(files_under(&[&temp.0]), before, "it is left as it was");
        }
    }
}

/// A checkpoint saves to the directory its journal sits beside and to no
/// other, since the manifest it writes names that journal as a sibling.
#[test]
fn a_checkpoint_refuses_a_directory_its_journal_does_not_sit_beside() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("home.zdb");
    let elsewhere = temp.at("elsewhere.zdb");
    let collection = journaled(&path);
    add(&collection, 0..6);

    match collection.save(elsewhere.to_str().unwrap()) {
        Err(refusal) => {
            let words = refusal.to_string();
            assert!(
                words.ends_with("Call backup() to write a copy into another directory."),
                "{words}"
            );
            let Error::JournalDirectoryMismatch { journal, target } = refusal else {
                panic!("expected a refusal of the directory, got {refusal:?}");
            };
            assert!(journal.ends_with("home.zdb.zdbjournal"), "{journal}");
            assert_eq!(target, elsewhere.to_str().unwrap());
        }
        Ok(()) => panic!("expected a refusal"),
    }
    assert!(!elsewhere.exists(), "nothing was written");
    // Its own directory, named the long way round, is still its own.
    let same = path.parent().unwrap().join(".").join("home.zdb");
    collection.save(same.to_str().unwrap()).unwrap();
    assert_eq!(collection.journal_sequence(), 7);

    // And a collection with no journal saves wherever it is asked to.
    let plain = Collection::build(declaration(), None);
    add(&plain, 0..6);
    plain.save(elsewhere.to_str().unwrap()).unwrap();
    assert!(elsewhere.is_dir());
}

/// The journal's directory takes no part in a directory's own listing: a
/// save writes the directory and the lock file beside it, and nothing else.
#[test]
fn an_unjournaled_save_writes_the_directory_and_its_lock_file_alone() {
    let temp = TempDir::new("journal-tests");
    let path = temp.at("alone.zdb");
    let collection = Collection::build(declaration(), None);
    add(&collection, 0..3);
    collection.save(path.to_str().unwrap()).unwrap();
    let mut beside: Vec<String> = std::fs::read_dir(&temp.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    beside.sort();
    assert_eq!(beside, ["alone.zdb", "alone.zdb.zdblock"]);
    let storage = FsStorage::at(&path).unwrap();
    assert!(!storage.journal_exists());
    assert!(!storage.legacy_journal_exists());
}

/// One page, so a recovered collection is compared by what a caller sees as
/// well as by its ids.
fn page(collection: &Collection) -> Vec<(String, f32)> {
    let params = collection.search_params(10, None, false, None).unwrap();
    collection
        .search_one(&[1.5, 3.0], None, params)
        .unwrap()
        .iter()
        .map(|hit| (hit.id().to_string(), hit.score()))
        .collect()
}
