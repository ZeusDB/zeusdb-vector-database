//! An `add` with `overwrite` that goes into the journal in parts.
//!
//! A batch that replaces held records is handed to the journal as one
//! removal naming them, their new records and a commit. It goes in parts,
//! each with a removal, inserts and a commit of its own, where one removal
//! would pass the ceiling on a record and where the training set fills. A
//! part names the ids whose new records it holds and no other, so a process
//! that stops anywhere in the call leaves each id its old record or its new
//! one at the next load, and never neither.
//!
//! Two proofs hold that for each of the two cuts. One takes the journal a
//! whole call leaves, ends it after every entry and inside every entry, and
//! opens it beside the directory from before the call. The other runs the
//! call in a process of its own that aborts, as `crash_tests` does for a
//! script, at every point the call passes and at every pass of it. Each
//! opened collection is held to more than the rule: the parts whose commit
//! the journal holds are in, and no part after them is.
//!
//! A stop of the call that trains takes longer, since each load of it holds
//! a training set, so the ordinary run stops that call at the points between
//! two parts, and `ZEUSDB_KILL_MATRIX=full` at every point.

#![allow(clippy::disallowed_types)]

use std::collections::HashMap;
use std::path::Path;

use serde_json::json;
use zeusdb_vector_core::{
    KillPoint, OperationKind, JOURNAL_RECORD_HEADER_BYTES, JOURNAL_RECORD_OVERHEAD_BYTES,
    SEGMENT_HEADER_BYTES,
};

use super::crash_tests::OVERWRITE_POINTS;
use super::journal_support::{
    copy_journaled, sink_over, FaultyStorage, LoweredPayload, Segments, TempDir,
};
use super::{Added, Collection, Declaration, ParsedRecord, StorageMode};
use crate::journal::{journal_path, Durability};

// ============================================================================
// THE CALL
// ============================================================================

/// The ceiling [`Cut::Ceiling`] runs under. The removal of two ids takes 212
/// bytes, the removal of three 316, and an insert of the call 153.
const LOWERED: usize = 250;

/// What cuts the call into parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The ceiling on a record, which the removal of two ids is within and
    /// the removal of three is past.
    Ceiling,
    /// A training set one record short. A replaced record leaves the set and
    /// joins it again, so each one ends a part, until a new record fills the
    /// set and the collection trains.
    Training,
}

impl Cut {
    /// The parts the call goes in as, each by the records it holds, in
    /// order. A name with an `r` is held before the call, and one with an `n`
    /// is new. The empty part is the training's record, which has a commit of
    /// its own.
    fn parts(self) -> &'static [&'static [&'static str]] {
        match self {
            Cut::Ceiling => &[&["r0", "r1"], &["n0", "r2", "r3"], &["r4"]],
            Cut::Training => &[&["r0"], &["r1"], &["n0"], &[], &["r2", "r3"]],
        }
    }

    /// The records the collection holds before the call, `r0` and on.
    fn held(self) -> usize {
        match self {
            Cut::Ceiling => 8,
            Cut::Training => 999,
        }
    }

    /// How many times the call passes `point`.
    fn passes(self, point: KillPoint) -> usize {
        let parts = self.parts();
        let records: usize = parts.iter().map(|part| part.len()).sum();
        let filled = parts.iter().filter(|part| !part.is_empty()).count();
        let removals = parts
            .iter()
            .filter(|part| part.iter().any(|name| name.starts_with('r')))
            .count();
        match point {
            KillPoint::AddMidAppend => removals + records + (parts.len() - filled),
            KillPoint::OverwriteAfterRemovalAppend => removals,
            KillPoint::AddAfterAppendBeforeCommit | KillPoint::AddAfterCommitBeforeApply => filled,
            KillPoint::AddAfterCommitRecord => parts.len(),
            _ => 1,
        }
    }

    /// The collection before the call, with no journal.
    fn collection(self) -> Collection {
        let declaration = Declaration::validate(4, "l2", 4, 50, 1000, vec![]).unwrap();
        let quantization = (self == Cut::Training).then(|| {
            declaration
                .quantization(2, 2, 1000, None, StorageMode::QuantizedWithRaw)
                .unwrap()
        });
        let collection = Collection::build(declaration, quantization);
        let held = (0..self.held())
            .map(|i| record(&format!("r{i}"), false))
            .collect();
        let added = collection.add_records(held, vec![], false);
        assert_eq!(added.total_errors, 0, "{:?}", added.errors);
        collection
    }

    /// The directory at `path` before the call, with an empty journal.
    fn before(self, path: &Path) {
        self.collection()
            .journal_to(path.to_str().unwrap(), Durability::PerCall)
            .unwrap();
    }

    /// Make the call on `collection`.
    fn call(self, collection: &Collection) -> Added {
        let _lowered = (self == Cut::Ceiling).then(|| LoweredPayload::to(LOWERED));
        let batch = self.parts().concat();
        let batch = batch.iter().map(|name| record(name, true)).collect();
        collection.add_records(batch, vec![], true)
    }

    /// Hold `collection` to the first `applied` parts of the call: each id
    /// they name has its new record, every other id held before the call has
    /// its old one, and no other id is there. So no id has lost its record.
    fn holds(self, collection: &Collection, applied: usize, what: &str) {
        let new = self.parts()[..applied].concat();
        let old = (0..self.held())
            .map(|i| format!("r{i}"))
            .filter(|name| !new.contains(&name.as_str()))
            .map(|name| record(&name, false));
        let expected: Vec<ParsedRecord> = new
            .iter()
            .map(|name| record(name, true))
            .chain(old)
            .collect();
        assert_eq!(collection.len(), expected.len(), "{what}");
        let ids = expected.iter().map(|record| record.id.clone()).collect();
        let held = collection
            .records(ids, true, true)
            .unwrap_or_else(|error| panic!("{what}: an id has neither record: {error}"));
        for (held, expected) in held.iter().zip(&expected) {
            assert_eq!(held.id, expected.id, "{what}");
            assert_eq!(held.vector.as_ref(), Some(&expected.vector), "{what}");
            assert_eq!(held.metadata["new"], expected.metadata["new"], "{what}");
        }
    }
}

/// The record `name`, as the collection holds it before the call or as the
/// call gives it. Its id is a hundred bytes, so the removal of a few ids is
/// longer than any insert.
fn record(name: &str, new: bool) -> ParsedRecord {
    let i: usize = name[1..].parse().unwrap();
    ParsedRecord {
        id: format!("{name:-<100}"),
        vector: vec![
            (i % 31) as f32,
            (i % 17) as f32,
            (i % 7) as f32,
            if new { 0.5 } else { 0.25 },
        ],
        sparse: None,
        metadata: HashMap::from([("new".to_string(), json!(new))]),
    }
}

fn recover(path: &Path) -> Collection {
    Collection::recover(path.to_str().unwrap(), None, Durability::PerCall)
        .unwrap_or_else(|error| panic!("{} does not open: {error}", path.display()))
        .0
}

/// Remove the directory at `path` and the journal beside it.
fn remove(path: &Path) {
    std::fs::remove_dir_all(path).unwrap();
    std::fs::remove_dir_all(journal_path(path).unwrap()).unwrap();
}

/// The whole entries of a segment, each by its kind and the bytes it takes.
fn entries(segment: &[u8]) -> Vec<(OperationKind, std::ops::Range<usize>)> {
    let mut entries = Vec::new();
    let mut at = SEGMENT_HEADER_BYTES;
    while let Some(header) = segment.get(at..at + JOURNAL_RECORD_HEADER_BYTES) {
        let payload = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let end = at + JOURNAL_RECORD_OVERHEAD_BYTES + payload;
        if end > segment.len() {
            break;
        }
        let kind = u16::from_le_bytes(header[12..14].try_into().unwrap());
        entries.push((OperationKind::from_code(kind).unwrap(), at..end));
        at = end;
    }
    entries
}

/// How many parts have their commit in the one segment beside `path`.
fn committed(path: &Path) -> usize {
    let journal = Segments::of(path);
    assert_eq!(journal.numbers.len(), 1);
    entries(&journal.bytes[0])
        .iter()
        .filter(|(kind, _)| *kind == OperationKind::Commit)
        .count()
}

// ============================================================================
// THE JOURNAL OF THE CALL, ENDED AT EVERY PLACE
// ============================================================================

/// Open the journal of the whole call beside the directory from before it,
/// ended after every entry and halfway through every entry. A call writes
/// nothing but these entries, each at the end of the one before, so these are
/// the journals a stopped process leaves.
fn holds_wherever_the_journal_ends(cut: Cut) {
    let temp = TempDir::new("overwrite-tests");
    let path = temp.at("before.zdb");
    cut.before(&path);
    let called = copy_journaled(&path, "called.zdb");
    let collection = recover(&called);
    let added = cut.call(&collection);
    assert_eq!(added.total_errors, 0, "{:?}", added.errors);
    cut.holds(&collection, cut.parts().len(), "the whole call");
    drop(collection);
    assert_eq!(committed(&called), cut.parts().len());

    let journal = Segments::of(&called);
    let segment = &journal.bytes[0];
    let entries = entries(segment);
    let mut ends = vec![SEGMENT_HEADER_BYTES];
    for (_, bytes) in &entries {
        ends.extend([(bytes.start + bytes.end) / 2, bytes.end]);
    }
    assert_eq!(ends.last(), Some(&segment.len()));
    for end in ends {
        let opened = copy_journaled(&path, "opened.zdb");
        std::fs::write(&Segments::of(&opened).files[0], &segment[..end]).unwrap();
        let applied = entries
            .iter()
            .filter(|(kind, bytes)| *kind == OperationKind::Commit && bytes.end <= end)
            .count();
        let what = format!("a journal of {end} bytes");
        cut.holds(&recover(&opened), applied, &what);
        remove(&opened);
    }
}

/// An overwrite whose removal would pass the ceiling holds each id under its
/// old record or its new one, wherever in the call its journal ends.
#[test]
fn an_overwrite_past_the_ceiling_holds_each_id_wherever_its_journal_ends() {
    holds_wherever_the_journal_ends(Cut::Ceiling);
}

/// An overwrite that fills the training set holds the same.
#[test]
fn an_overwrite_that_trains_holds_each_id_wherever_its_journal_ends() {
    holds_wherever_the_journal_ends(Cut::Training);
}

/// A part whose commit fails keeps the parts before it, in the collection and
/// at the next load. The call names every record of that part and of the
/// parts after it, each of which keeps its old record, and the same call
/// goes in whole once a checkpoint has cleared the failure.
#[test]
fn a_part_whose_commit_fails_keeps_the_parts_before_it() {
    let cut = Cut::Ceiling;
    let temp = TempDir::new("overwrite-tests");
    let path = temp.at("failed.zdb");
    let storage = FaultyStorage::at(&path);
    let collection = cut.collection();
    let sink = sink_over(
        &storage,
        &path,
        collection.collection_id(),
        Durability::PerCall,
    );
    collection.attach_sink(Box::new(sink));
    collection.save(path.to_str().unwrap()).unwrap();

    storage.faults.syncs.arm(1, 1);
    let added = cut.call(&collection);
    let refused = cut.parts()[1..].concat();
    assert_eq!(added.total_errors, refused.len(), "{:?}", added.errors);
    for (error, name) in added.errors.iter().zip(refused) {
        let named = format!("Vector {}: ", record(name, true).id);
        assert!(error.starts_with(&named), "{error}");
    }
    cut.holds(&collection, 1, "after the failure");
    let copy = copy_journaled(&path, "copy.zdb");
    cut.holds(&recover(&copy), 1, "a load after the failure");

    collection.checkpoint().unwrap();
    assert_eq!(cut.call(&collection).total_errors, 0);
    cut.holds(&collection, cut.parts().len(), "the call again");
}

// ============================================================================
// THE CALL, STOPPED AT EVERY POINT
// ============================================================================

const ENV_DIR: &str = "ZEUSDB_OVERWRITE_DIR";
const ENV_TRAINS: &str = "ZEUSDB_OVERWRITE_TRAINS";
const ENV_POINT: &str = "ZEUSDB_OVERWRITE_POINT";
const ENV_PASSES: &str = "ZEUSDB_OVERWRITE_PASSES";
const ENV_MARKER: &str = "ZEUSDB_OVERWRITE_MARKER";

/// The name of the child test, as `--exact` spells it.
const CHILD_TEST: &str = "collection::overwrite_tests::the_overwrites_child";

/// The child of the tests below, run in a process of its own, which opens the
/// directory it is given and makes the call armed to abort. A run that
/// reaches it with nothing in the environment does nothing.
#[test]
#[ignore = "the parent runs this in a process of its own, armed to abort"]
fn the_overwrites_child() {
    let Ok(dir) = std::env::var(ENV_DIR) else {
        return;
    };
    #[cfg(windows)]
    super::crash_tests::abort_quietly();
    let given = |name: &str| std::env::var(name).unwrap();
    let cut = if given(ENV_TRAINS) == "true" {
        Cut::Training
    } else {
        Cut::Ceiling
    };
    let point = KillPoint::from_name(&given(ENV_POINT)).unwrap();
    let passes = given(ENV_PASSES).parse().unwrap();
    let collection = recover(Path::new(&dir));
    zeusdb_vector_core::kill_arm_after(point, passes, Path::new(&given(ENV_MARKER)));
    cut.call(&collection);
}

/// Make the call in a process that aborts at each of `points`, at every pass
/// of it, and open what the process left. The same call then goes in whole
/// and comes back at the next load.
fn holds_wherever_the_call_stops(cut: Cut, points: &[KillPoint]) {
    let temp = TempDir::new("overwrite-tests");
    let before = temp.at("before.zdb");
    cut.before(&before);
    for &point in points {
        for passes in 0..cut.passes(point) {
            let what = format!("pass {passes} of {}", point.name());
            let dir = copy_journaled(&before, "stopped.zdb");
            let marker = temp.at("stopped.marker");
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", CHILD_TEST, "--ignored", "--nocapture"])
                .env(ENV_DIR, &dir)
                .env(ENV_TRAINS, (cut == Cut::Training).to_string())
                .env(ENV_POINT, point.name())
                .env(ENV_PASSES, passes.to_string())
                .env(ENV_MARKER, &marker)
                .output()
                .expect("the child runs");
            assert!(marker.exists(), "{what}: the call never reached it");
            assert!(!child.status.success(), "{what}: the child did not abort");
            let parts = committed(&dir);
            let opened = recover(&dir);
            cut.holds(&opened, parts, &what);
            let added = cut.call(&opened);
            assert_eq!(added.total_errors, 0, "{what}: {:?}", added.errors);
            drop(opened);
            cut.holds(&recover(&dir), cut.parts().len(), &what);
            std::fs::remove_file(&marker).unwrap();
            remove(&dir);
        }
    }
}

/// An overwrite whose removal would pass the ceiling holds each id under its
/// old record or its new one, wherever in the call the process stops.
#[test]
fn an_overwrite_past_the_ceiling_holds_each_id_wherever_it_stops() {
    holds_wherever_the_call_stops(Cut::Ceiling, OVERWRITE_POINTS);
}

/// An overwrite that fills the training set holds the same.
#[test]
fn an_overwrite_that_trains_holds_each_id_wherever_it_stops() {
    let between = [
        KillPoint::AddAfterCommitRecord,
        KillPoint::AddAfterCommitBeforeApply,
    ];
    let points = if std::env::var("ZEUSDB_KILL_MATRIX").as_deref() == Ok("full") {
        OVERWRITE_POINTS
    } else {
        &between
    };
    holds_wherever_the_call_stops(Cut::Training, points);
}
