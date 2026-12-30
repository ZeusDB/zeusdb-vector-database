//! The upgrade of a journaled directory below format 5.0.0.
//!
//! Below 5.0.0 a journaled directory keeps its journal in one file at
//! journal format version 1. A load replays it and writes the directory
//! again at 5.0.0 with a journal of segments, then deletes the file. These
//! tests hold the upgrade to the journaled fixtures kept under
//! `tests/fixtures/formats`, and to the same directories edited by hand
//! where a rule needs a case the fixtures do not hold. Every test loads a
//! copy, since a load writes to the directory it opens.

#![allow(clippy::disallowed_types)]

use std::path::{Path, PathBuf};

use serde_json::json;
use zeusdb_vector_core::{Error, FsStorage, Storage};

use super::journal_support::{
    copy_fixture, date_manifest, expected_of, files_under, fixture_expected, holds_fixture,
    manifest, quarantine_of, rewrite_manifest, warned, with_an_earlier_record, Quarantine,
    Segments, TempDir, FIXTURES,
};
use super::{Collection, ParsedRecord};
use crate::journal::{journal_path, CheckpointTaken, Durability, JournalPolicy, Note};

fn recover(path: &Path) -> Result<(Collection, crate::Recovery), Error> {
    Collection::recover(path.to_str().unwrap(), None, Durability::PerCall)
}

fn legacy_journal(path: &Path) -> PathBuf {
    FsStorage::at(path)
        .unwrap()
        .legacy_journal_path()
        .to_path_buf()
}

/// A load that does not repair, and one that does.
fn loads() -> [JournalPolicy; 2] {
    [
        JournalPolicy::Replay(Durability::PerCall),
        JournalPolicy::Repair(Durability::PerCall),
    ]
}

/// Every file of a fixture's copy but the lock file a load creates beside
/// the directory.
fn fixture_files(folder: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    files_under(&[folder])
        .into_iter()
        .filter(|(path, _)| path.extension().is_none_or(|e| e != "zdblock"))
        .collect()
}

/// Each fixture opens with every record it recorded, is written again at
/// 5.0.0 with a journal of segments carrying the sequence on, and its file
/// at journal format version 1 goes, with no quarantine folder. A second open
/// replays nothing and holds the same, and a record added after the upgrade
/// survives a third.
#[test]
fn every_fixture_upgrades_to_5_0_0_with_every_record_it_recorded() {
    for name in FIXTURES {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        let expected = fixture_expected(name);
        let format = expected["format_version"].as_str().unwrap().to_string();
        let torn = expected["torn_sequence"].as_u64().unwrap();
        assert!(legacy_journal(&path).is_file(), "{name}");

        let (upgraded, report) = recover(&path).unwrap();
        holds_fixture(&upgraded, name).unwrap();
        assert_eq!(
            report.upgraded_from.as_deref(),
            Some(format.as_str()),
            "{name}"
        );
        assert_eq!(
            report.checkpoint_taken,
            Some(CheckpointTaken::Upgrade),
            "{name}"
        );
        assert_eq!(report.format_version, format, "{name}");
        assert_eq!(
            report.replayed as u64,
            expected["records_in_journal"].as_u64().unwrap(),
            "{name}: every whole record above the checkpoint"
        );
        assert_eq!(
            report.damage.as_ref().map(|damage| damage.kind),
            Some("torn_tail"),
            "{name}"
        );
        assert_eq!(report.read_only, None);

        let m = manifest(&path);
        assert_eq!(m["format_version"], json!("5.0.0"), "{name}");
        assert_eq!(m["journal"]["file"], json!("journaled.zdb.zdbjournal"));
        assert_eq!(m["journal"]["sequence"], json!(torn - 1), "{name}");
        assert_eq!(m["identity"]["sequence"], json!(torn - 1), "{name}");
        assert!(!legacy_journal(&path).exists(), "{name}: the file went");
        let quarantine = journal_path(&path).unwrap().join("quarantine");
        assert!(!quarantine.exists(), "{name}: no quarantine folder is made");
        let segments = Segments::of(&path);
        assert_eq!(
            segments.numbers,
            vec![torn],
            "{name}: the sequence carries on"
        );
        assert_eq!(
            zeusdb_vector_core::read_segment_header(&segments.bytes[0], "s")
                .unwrap()
                .base,
            expected_of(&path).base
        );
        let written = upgraded.len();
        drop(upgraded);

        let (reopened, report) = recover(&path).unwrap();
        holds_fixture(&reopened, name).unwrap();
        assert_eq!(report.upgraded_from, None);
        assert_eq!(report.replayed, 0);
        assert_eq!(report.format_version, "5.0.0");
        let dim = expected["dim"].as_u64().unwrap() as usize;
        let added = reopened.add_records(
            vec![ParsedRecord {
                id: "after".to_string(),
                vector: vec![0.25; dim],
                sparse: None,
                metadata: Default::default(),
            }],
            vec![],
            false,
        );
        assert_eq!(added.total_errors, 0, "{name}: {:?}", added.errors);
        drop(reopened);

        let (third, report) = recover(&path).unwrap();
        assert_eq!(report.replayed, 1, "{name}");
        assert_eq!(third.len(), written + 1);
        assert!(third.contains("after"));
    }
}

/// The checkpoint alone opens a fixture as it stood at its last save, and
/// upgrades nothing: no file of the directory or its journal changes.
#[test]
fn a_fixtures_checkpoint_alone_upgrades_nothing() {
    for name in FIXTURES {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        let folder = path.parent().unwrap().to_path_buf();
        let before = fixture_files(&folder);
        let checkpoint = Collection::load_checkpoint_only(path.to_str().unwrap(), None).unwrap();
        let expected = fixture_expected(name);
        assert_eq!(
            checkpoint.len() as u64,
            expected["checkpoint_records"].as_u64().unwrap(),
            "{name}"
        );
        drop(checkpoint);
        assert_eq!(fixture_files(&folder), before, "{name}");
    }
}

/// A journal of format version 1 refused for what it holds leaves the
/// directory as it was, since the upgrade begins only once every record has
/// replayed: one with a corrupt middle, one naming another collection, and
/// one that is missing.
#[test]
fn a_refused_version_1_journal_leaves_the_directory_as_it_was() {
    let name = FIXTURES[0];
    let refused = |edit: &dyn Fn(&Path)| {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        edit(&path);
        let folder = path.parent().unwrap().to_path_buf();
        let before = fixture_files(&folder);
        let refusal = recover(&path).map(|_| ()).unwrap_err();
        assert_eq!(fixture_files(&folder), before, "nothing changed: {refusal}");
        assert_eq!(manifest(&path)["format_version"], json!("3.0.0"));
        refusal
    };

    let corrupt = refused(&|path| {
        let file = legacy_journal(path);
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[64 + 40] ^= 0x5a;
        std::fs::write(&file, bytes).unwrap();
    });
    assert!(
        matches!(corrupt, Error::JournalCorrupt { sequence: 1, .. }),
        "{corrupt}"
    );

    let foreign = refused(&|path| {
        let file = legacy_journal(path);
        let bytes = std::fs::read(&file).unwrap();
        let header = zeusdb_vector_core::encode_legacy_header(7, 1);
        let mut edited = header.to_vec();
        edited.extend_from_slice(&bytes[64..]);
        std::fs::write(&file, edited).unwrap();
    });
    assert!(
        matches!(foreign, Error::JournalNotThisCollection { .. }),
        "{foreign}"
    );

    let missing = refused(&|path| std::fs::remove_file(legacy_journal(path)).unwrap());
    match missing {
        Error::JournalMissing { recorded, .. } => assert_eq!(recorded, "journaled.zdb.zdbwal"),
        other => panic!("expected the journal to be missing, got {other}"),
    }
}

/// A process killed after the upgrade created the journal's empty
/// directory and before its checkpoint committed leaves that directory
/// beside the old one and its file, and the next load replays the file and
/// upgrades again.
#[test]
fn an_empty_journal_directory_beside_an_old_directory_is_upgraded_again() {
    let name = FIXTURES[2];
    let temp = TempDir::new("upgrade-tests");
    let path = copy_fixture(name, &temp.0);
    std::fs::create_dir(journal_path(&path).unwrap()).unwrap();
    let (upgraded, report) = recover(&path).unwrap();
    assert!(report.upgraded_from.is_some());
    holds_fixture(&upgraded, name).unwrap();
}

/// The quarantine that holds the journal of format version 1 of the directory
/// at `path` alone, being `bytes`.
fn holds_the_file(path: &Path, bytes: &[u8]) -> Quarantine {
    let name = legacy_journal(path).file_name().unwrap().to_owned();
    let files = vec![(name.to_string_lossy().into_owned(), bytes.to_vec())];
    (files, vec!["zdbwal-aside".to_string()], false)
}

/// The warning of a load of the directory `dir` that moved the journal of
/// format version 1 beside it.
fn moved(dir: &str) -> String {
    let path = Path::new(dir);
    let folder = journal_path(path).unwrap().join("quarantine/zdbwal-aside");
    let folder: PathBuf = folder.components().collect();
    format!(
        "The directory {dir} had a journal in the format of an earlier release beside it at {}, \
         and nothing on the disk shows that the directory holds every change in it. The file is \
         in {} now, and the index holds nothing that only that file holds. If an upgrade of this \
         directory stopped, or could not delete the file, nothing is missing, and you can delete \
         that folder. To get the changes in the file, put the directory that it belongs to at \
         another path, move the file beside it under the same name with .zdbwal at the end, and \
         load that path.",
        legacy_journal(path).display(),
        folder.display()
    )
}

/// The warning of a load of the directory `dir` that left the journal of
/// format version 1 beside it.
fn left(dir: &str) -> String {
    format!(
        "The directory {dir} has a second journal beside it at {}, in the format of an earlier \
         release, and nothing on the disk shows that the directory holds every change in it. The \
         index holds the changes of the directory and of its own journal, and nothing that only \
         that file holds. If an upgrade of this directory stopped, or you do not need that file, \
         move it away, and this warning stops. Otherwise drop this index, move this directory and \
         its own journal away, put back the directory that the file belongs to, and load that.",
        legacy_journal(Path::new(dir)).display()
    )
}

/// The one warning that a load of `dir` gives of a journal.
fn one_warning(report: &crate::Recovery, dir: &str) -> String {
    let [warning]: [String; 1] = report.journal_warnings(dir).try_into().unwrap();
    warning
}

/// A journal of format version 1 beside a 5.0.0 directory with a journal of
/// segments goes whole into a folder of its own in the quarantine where no
/// record in it is above the directory's sequence. One log record names the
/// folder. Where the file ends at the directory's sequence, as that of an
/// upgrade that stopped does, there is no warning, and where it ends below,
/// there is one. A second such file goes into another folder. One of another
/// collection stays where it is, with a warning at each load.
#[test]
fn a_version_1_journal_at_or_below_the_directory_is_set_aside() {
    let name = FIXTURES[1];
    for policy in loads() {
        for ends_below in [false, true] {
            let temp = TempDir::new("upgrade-tests");
            let path = copy_fixture(name, &temp.0);
            let dir = path.to_str().unwrap();
            let file = legacy_journal(&path);
            let original = std::fs::read(&file).unwrap();
            let (upgraded, _) = recover(&path).unwrap();
            if ends_below {
                let owner = [("owner".to_string(), "test".to_string())];
                upgraded.add_metadata(owner.into()).unwrap();
                upgraded.checkpoint().unwrap();
            }
            drop(upgraded);

            std::fs::write(&file, &original).unwrap();
            let (reopened, said) = warned(|| Collection::recover_with(dir, None, policy));
            let (reopened, report) = reopened.unwrap();
            assert_eq!(report.upgraded_from, None, "it is not upgraded again");
            let set_aside = |record: &&String| record.contains("journal_legacy_set_aside");
            assert_eq!(said.iter().filter(set_aside).count(), 1, "{said:?}");
            if ends_below {
                assert_eq!(one_warning(&report, dir), moved(dir));
            } else {
                assert!(report.notes.is_empty(), "{:?}", report.notes);
            }
            assert!(!file.exists());
            assert_eq!(quarantine_of(&path), holds_the_file(&path, &original));
            holds_fixture(&reopened, name).unwrap();
            drop(reopened);

            std::fs::write(&file, &original).unwrap();
            drop(recover(&path).unwrap());
            let (files, folders, _) = quarantine_of(&path);
            let one = holds_the_file(&path, &original);
            assert_eq!(files, [one.0.clone(), one.0].concat());
            assert_eq!(folders.len(), 2);
            assert!(folders[0].ends_with("Z-zdbwal-aside"), "{folders:?}");

            let mut foreign = zeusdb_vector_core::encode_legacy_header(7, 1).to_vec();
            foreign.extend_from_slice(&original[64..]);
            std::fs::write(&file, &foreign).unwrap();
            for _ in 0..2 {
                let (again, report) = Collection::recover_with(dir, None, policy).unwrap();
                assert_eq!(one_warning(&report, dir), left(dir));
                assert_eq!(std::fs::read(&file).unwrap(), foreign, "the file stays");
                holds_fixture(&again, name).unwrap();
            }
            assert_eq!(quarantine_of(&path).1, folders);
        }
    }
}

/// An upgrade deletes the journal of format version 1 that it replayed every
/// record of. Where it skipped a record, being one at or below the sequence
/// the directory had, it moves the file whole into the quarantine. It gives a
/// warning where the file ends below that sequence, and none where the file
/// reaches it, as that of a save that stopped does.
#[test]
fn an_upgrade_that_skips_a_record_sets_the_file_aside() {
    let name = FIXTURES[0];
    let torn = fixture_expected(name)["torn_sequence"].as_u64().unwrap();
    for (sequence, warns) in [(1, false), (torn, false), (torn + 1, true)] {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        let dir = path.to_str().unwrap();
        with_an_earlier_record(&path);
        let original = std::fs::read(legacy_journal(&path)).unwrap();
        rewrite_manifest(&path, |m| m["journal"]["sequence"] = json!(sequence));
        let (upgraded, report) = recover(&path).unwrap();
        assert!(report.upgraded_from.is_some());
        assert_eq!(report.skipped as u64, sequence.min(torn), "{report:?}");
        if sequence == 1 {
            holds_fixture(&upgraded, name).unwrap();
        }
        assert_eq!(quarantine_of(&path), holds_the_file(&path, &original));
        assert!(!legacy_journal(&path).exists());
        if warns {
            assert_eq!(one_warning(&report, dir), moved(dir), "{sequence}");
        } else {
            assert!(report.notes.is_empty(), "{sequence}: {:?}", report.notes);
        }
        let records = upgraded.len();
        drop(upgraded);
        let (again, report) = recover(&path).unwrap();
        assert_eq!(again.len(), records);
        assert!(report.notes.is_empty(), "{sequence}: {:?}", report.notes);
    }
}

/// A journal of format version 1 with no byte past the length of a header
/// holds no change. The load deletes one that names the directory's
/// collection, leaves an empty one, one that is cut and one that names
/// another collection, and notes none of them.
#[test]
fn a_version_1_journal_with_no_byte_past_its_header_goes_or_stays_in_silence() {
    let temp = TempDir::new("upgrade-tests");
    let path = copy_fixture(FIXTURES[0], &temp.0);
    let file = legacy_journal(&path);
    let header = std::fs::read(&file).unwrap()[..64].to_vec();
    drop(recover(&path).unwrap());
    let other = zeusdb_vector_core::encode_legacy_header(7, 1).to_vec();
    for (bytes, stays) in [
        (&header[..], false),
        (&[], true),
        (&header[..40], true),
        (&other, true),
    ] {
        std::fs::write(&file, bytes).unwrap();
        for policy in loads() {
            let dir = path.to_str().unwrap();
            let (_, report) = Collection::recover_with(dir, None, policy).unwrap();
            assert!(report.notes.is_empty(), "{:?}", report.notes);
            assert_eq!(file.exists(), stays, "{} bytes", bytes.len());
        }
    }
    assert!(!journal_path(&path).unwrap().join("quarantine").exists());
}

/// An upgrade that stopped once its directory was in place and before it
/// wrote its first segment leaves a journal's directory that holds no
/// segment and did not change after the save, beside the journal of format
/// version 1. The load opens every record, moves that journal into the
/// quarantine and notes nothing. Where the journal's directory changed after
/// the save, the load notes the journal. Where the journal of
/// format version 1 is of another collection, the load is refused.
#[test]
fn an_upgrade_that_stopped_before_its_first_segment_opens_with_every_record() {
    use std::cmp::Ordering::{Greater, Less};
    for name in FIXTURES {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        let upgraded_from = std::fs::read(legacy_journal(&path)).unwrap();
        drop(recover(&path).unwrap());
        let stopped = |saved, legacy: &[u8]| {
            for segment in Segments::of(&path).files {
                std::fs::remove_file(segment).unwrap();
            }
            std::fs::write(legacy_journal(&path), legacy).unwrap();
            date_manifest(&path, saved);
            recover(&path)
        };

        let (opened, report) = stopped(Greater, &upgraded_from).unwrap();
        holds_fixture(&opened, name).unwrap();
        assert!(report.notes.is_empty(), "{name}: {:?}", report.notes);
        drop(opened);

        let (opened, report) = stopped(Less, &upgraded_from).unwrap();
        holds_fixture(&opened, name).unwrap();
        assert!(
            matches!(report.notes[..], [Note::JournalEmpty(_)]),
            "{name}: {:?}",
            report.notes
        );
        drop(opened);

        let mut foreign = zeusdb_vector_core::encode_legacy_header(7, 1).to_vec();
        foreign.extend_from_slice(&upgraded_from[64..]);
        assert!(
            matches!(
                stopped(Greater, &foreign),
                Err(Error::JournalSegmentsMissing { .. })
            ),
            "{name}"
        );
    }
}

/// A journal of format version 1 beside a directory with a journal of segments
/// stays where it is where a record in it is above the directory's sequence.
/// The directory opens with its own journal, and the load notes the other.
#[test]
fn a_version_1_journal_the_directory_does_not_hold_is_left_and_noted() {
    let temp = TempDir::new("upgrade-tests");
    let source = copy_fixture(FIXTURES[0], &temp.0);
    let path = temp.at("beside.zdb");
    let dir = path.to_str().unwrap();
    let checkpoint = Collection::load_checkpoint_only(source.to_str().unwrap(), None).unwrap();
    checkpoint.journal_to(dir, Durability::PerCall).unwrap();
    let records = checkpoint.len();
    drop(checkpoint);
    let file = legacy_journal(&path);
    std::fs::copy(legacy_journal(&source), &file).unwrap();
    let journal = file.display().to_string();
    for policy in loads() {
        let (opened, report) = Collection::recover_with(dir, None, policy).unwrap();
        assert_eq!(opened.len(), records);
        assert!(file.is_file());
        assert_eq!(report.notes, [Note::LegacyJournalLeft(journal.clone())]);
        assert_eq!(one_warning(&report, dir), left(dir));
    }
}

/// A directory below format 5.0.0 put back beside the journal of its own
/// upgrade, which holds a segment, is refused by name, by a load that repairs
/// as by one that does not, and nothing changes. The checkpoint alone opens,
/// and once that journal is moved away the load upgrades the directory.
#[test]
fn a_directory_below_5_0_0_beside_a_journal_with_a_segment_is_refused() {
    for name in FIXTURES {
        let temp = TempDir::new("upgrade-tests");
        let path = copy_fixture(name, &temp.0);
        let dir = path.to_str().unwrap();
        drop(recover(&path).unwrap());
        let earlier = copy_fixture(name, &temp.at("earlier"));
        std::fs::remove_dir_all(&path).unwrap();
        std::fs::rename(&earlier, &path).unwrap();
        std::fs::rename(legacy_journal(&earlier), legacy_journal(&path)).unwrap();
        let journal = journal_path(&path).unwrap();
        let before = fixture_files(&temp.0);
        for policy in loads() {
            let refusal = match Collection::recover_with(dir, None, policy) {
                Err(refusal @ Error::UpgradeBesideJournal { .. }) => refusal.to_string(),
                other => panic!("{name}: expected a refusal, got {:?}", other.map(|_| ())),
            };
            let named = format!(
                "The directory {dir} is at format {}, and the journal beside it at {} belongs to \
                 another directory that was at that path.",
                fixture_expected(name)["format_version"].as_str().unwrap(),
                journal.display()
            );
            assert!(refusal.starts_with(&named), "{refusal}");
            assert_eq!(fixture_files(&temp.0), before, "{name}: nothing changed");
        }
        drop(Collection::load_checkpoint_only(dir, None).unwrap());
        std::fs::rename(&journal, temp.at("moved.zdbjournal")).unwrap();
        let (upgraded, _) = recover(&path).unwrap();
        holds_fixture(&upgraded, name).unwrap();
    }
}

/// The fixtures themselves are untouched, read only by the tests that copy
/// them: each folder holds its directory, the file at journal format version
/// 1 and its expected records, and no load has written to it.
#[test]
fn the_fixtures_are_untouched() {
    for name in FIXTURES {
        let folder = super::journal_support::fixture_folder(name);
        let directory = folder.join("journaled.zdb");
        assert!(directory.join("manifest.json").is_file(), "{name}");
        assert!(legacy_journal(&directory).is_file(), "{name}");
        assert!(
            !journal_path(&directory).unwrap().exists(),
            "{name}: never upgraded"
        );
        assert!(
            !folder.join("journaled.zdb.zdblock").exists(),
            "{name}: never loaded"
        );
        let expected = fixture_expected(name);
        assert_eq!(
            manifest(&directory)["format_version"],
            expected["format_version"],
            "{name}"
        );
        assert_eq!(
            std::fs::metadata(legacy_journal(&directory)).unwrap().len(),
            expected["journal_bytes"].as_u64().unwrap(),
            "{name}"
        );
    }
}
