//! A point a test aborts the process at.
//!
//! Recovery from a crash is proved by killing a real process in the middle
//! of a real write. An injected error is a different thing: it unwinds, its
//! destructors run, buffered bytes are flushed and files are closed, and a
//! killed process does none of that. So the tests that hold the journal to
//! its contract abort at a named point instead, and this is the hook the
//! abort runs from.
//!
//! # What it costs a build that ships
//!
//! Nothing. Everything below is compiled away when `debug_assertions` are
//! off, which the release profile leaves them, so the wheel carries neither
//! the check nor the names. The dev profile the tests run under and the
//! `checked` profile leave them on, which is where the matrix runs. See the
//! `[profile]` tables in the workspace manifest.
//!
//! # A pause at a point
//!
//! A test that holds a write between two of its steps arms a pause at one of
//! these points instead, under the `pause-points` feature and in this crate's
//! own tests, and `at` holds the armed thread there before it reads whether
//! the process is armed to abort; see `panic_point`. Every other build
//! compiles none of it.
//!
//! # Why the points are an enum
//!
//! Every point is declared once in [`KillPoint`], and a process is armed by
//! the discriminant rather than by a name, so the check on a live path is one
//! relaxed atomic load and an integer comparison and takes no lock at all. A
//! point added to a mutation path has to be added here first, which is what
//! keeps the set of them in one place.
//!
//! # How a point is used
//!
//! A parent process spawns a child armed at one point. The child runs its
//! script, reaches the point, writes the marker file so the parent knows the
//! point was reached rather than skipped, and aborts. The parent then opens
//! the directory the child left and holds it to what the child had
//! acknowledged.

/// Every point a process can be aborted at.
///
/// Eleven inside an `add`, three of them reached only where its commit
/// fails and one only in an overwrite, two in a roll by size, eleven inside
/// a checkpoint, five inside a backup, four inside the upgrade of a journal
/// of format version 1, three inside a repair, nine where a load sets a
/// journal's files aside, two where a segment is created, two where a load
/// deletes the segment it passed over, one with the lock held, and one
/// inside the close-up on removal, each named for the step it follows,
/// precedes or falls inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum KillPoint {
    /// Before the first record of a batch is handed to the sink.
    AddBeforeFirstAppend = 0,
    /// With half a record's bytes written and no more.
    AddMidAppend,
    /// After an overwrite segment's removal record is handed over and
    /// before its first insert is.
    OverwriteAfterRemovalAppend,
    /// After the second record of a batch is handed over.
    AddAfterSecondAppend,
    /// After every record of a segment is handed over and before the commit.
    AddAfterAppendBeforeCommit,
    /// After the commit record is written and before it is synced.
    AddAfterCommitRecord,
    /// After the commit and before the first record is installed.
    AddAfterCommitBeforeApply,
    /// After every record of the call is installed.
    AddAfterApply,
    /// After a commit's sync failed and before the abort is written.
    AddAfterFailedCommit,
    /// With half an abort record's bytes written and no more.
    AddMidAbort,
    /// After the abort record is written and before it is synced.
    AddAfterAbortBeforeSync,
    /// After a full segment is synced and before the next one is created.
    RollAfterSeal,
    /// After the next segment is created and before a record lands in it.
    RollAfterCreate,
    /// After the journal is synced and the sequence recorded, before the save.
    CheckpointBeforeSave,
    /// After the save has written every artefact but the graph dump.
    SaveAfterArtefacts,
    /// After the graph dump.
    SaveAfterDump,
    /// After the manifest, which is the last file the save writes.
    SaveAfterManifest,
    /// Between the two renames, with the whole index beside the target and
    /// nothing at it.
    SaveBetweenRenames,
    /// After the staged directory is in place.
    SaveAfterCommit,
    /// After the save and before the journal rolls onto a segment naming it.
    CheckpointAfterSaveBeforeRoll,
    /// After the header naming the checkpoint is written over that of the
    /// segment that stood under the new one's name, and before its sync.
    CheckpointAfterHeader,
    /// After the segment naming the checkpoint is created and synced, and
    /// before any segment the checkpoint holds is deleted.
    CheckpointAfterRoll,
    /// After the first segment the checkpoint holds is deleted.
    CheckpointMidDelete,
    /// After every segment the checkpoint holds is deleted.
    CheckpointAfterDelete,
    /// After a backup has synced the journal and before it stages anything.
    BackupAfterSync,
    /// After a backup has written every artefact and the graph dump into
    /// its staging directory, and before the manifest.
    BackupAfterArtefacts,
    /// After the backup's manifest, the last file it writes.
    BackupAfterManifest,
    /// Between a backup's two renames, with the target's previous directory
    /// beside it and nothing at it.
    BackupBetweenRenames,
    /// After the backup's directory is in place.
    BackupAfterCommit,
    /// After a journal of format version 1 is replayed and before the
    /// checkpoint that upgrades its directory.
    UpgradeAfterReplay,
    /// After the upgrading checkpoint's directory is in place and before its
    /// journal's first segment is created.
    UpgradeAfterCommit,
    /// After that segment is created and before the version 1 file goes.
    UpgradeAfterSegment,
    /// After the version 1 file is removed.
    UpgradeAfterOldRemoved,
    /// After a repair has copied every byte it sets aside into its
    /// quarantine folder, and before the journal changes.
    RepairAfterQuarantine,
    /// After a repair has cut the journal and removed the segments after the
    /// cut, and before its checkpoint.
    RepairAfterCut,
    /// After a repair's checkpoint has committed and rolled the journal, and
    /// before the repair is marked finished.
    RepairAfterCheckpoint,
    /// After the folder that takes stale segments is made, and before the
    /// one whose name the new segment takes is copied there.
    AsideBeforeCopy,
    /// After that copy is synced, and before the segment is cut.
    AsideAfterCopy,
    /// After that segment is cut to its header, and before the new header is
    /// written over it.
    AsideAfterCut,
    /// Before the first stale segment is moved.
    AsideBeforeMove,
    /// After a stale segment is moved.
    AsideMidMove,
    /// After the last stale segment is moved, and before the sync.
    AsideAfterMove,
    /// After that sync.
    AsideAfterSync,
    /// Before a journal of format version 1 is moved.
    AsideLegacyBeforeMove,
    /// After it is moved, and before the sync.
    AsideLegacyAfterMove,
    /// After a segment's file is created, and before its header is written.
    SegmentAfterCreate,
    /// After that header is written, and before its sync.
    SegmentAfterHeader,
    /// After a load has given its report, and before the segment it passed
    /// over is deleted.
    PassedOverBeforeDelete,
    /// After that segment is deleted, and before the sync.
    PassedOverAfterDelete,
    /// After `journal_to` takes the collection's lock and before anything is
    /// written.
    LockHeld,
    /// Inside the close-up a removal batch runs where it leaves more holes
    /// than the bound, after every structure's part is built off to the side
    /// and before any is swapped in, which is after the batch's record is
    /// committed.
    RemovalMidCloseUp,
}

impl KillPoint {
    /// Every point, in the order a run reaches them.
    pub const ALL: &'static [KillPoint] = &[
        KillPoint::AddBeforeFirstAppend,
        KillPoint::AddMidAppend,
        KillPoint::OverwriteAfterRemovalAppend,
        KillPoint::AddAfterSecondAppend,
        KillPoint::AddAfterAppendBeforeCommit,
        KillPoint::AddAfterCommitRecord,
        KillPoint::AddAfterCommitBeforeApply,
        KillPoint::AddAfterApply,
        KillPoint::AddAfterFailedCommit,
        KillPoint::AddMidAbort,
        KillPoint::AddAfterAbortBeforeSync,
        KillPoint::RollAfterSeal,
        KillPoint::RollAfterCreate,
        KillPoint::CheckpointBeforeSave,
        KillPoint::SaveAfterArtefacts,
        KillPoint::SaveAfterDump,
        KillPoint::SaveAfterManifest,
        KillPoint::SaveBetweenRenames,
        KillPoint::SaveAfterCommit,
        KillPoint::CheckpointAfterSaveBeforeRoll,
        KillPoint::CheckpointAfterHeader,
        KillPoint::CheckpointAfterRoll,
        KillPoint::CheckpointMidDelete,
        KillPoint::CheckpointAfterDelete,
        KillPoint::BackupAfterSync,
        KillPoint::BackupAfterArtefacts,
        KillPoint::BackupAfterManifest,
        KillPoint::BackupBetweenRenames,
        KillPoint::BackupAfterCommit,
        KillPoint::UpgradeAfterReplay,
        KillPoint::UpgradeAfterCommit,
        KillPoint::UpgradeAfterSegment,
        KillPoint::UpgradeAfterOldRemoved,
        KillPoint::RepairAfterQuarantine,
        KillPoint::RepairAfterCut,
        KillPoint::RepairAfterCheckpoint,
        KillPoint::AsideBeforeCopy,
        KillPoint::AsideAfterCopy,
        KillPoint::AsideAfterCut,
        KillPoint::AsideBeforeMove,
        KillPoint::AsideMidMove,
        KillPoint::AsideAfterMove,
        KillPoint::AsideAfterSync,
        KillPoint::AsideLegacyBeforeMove,
        KillPoint::AsideLegacyAfterMove,
        KillPoint::SegmentAfterCreate,
        KillPoint::SegmentAfterHeader,
        KillPoint::PassedOverBeforeDelete,
        KillPoint::PassedOverAfterDelete,
        KillPoint::LockHeld,
        KillPoint::RemovalMidCloseUp,
    ];

    /// What a case names the point, which is what a directory and a marker
    /// are named after.
    pub fn name(self) -> &'static str {
        match self {
            KillPoint::AddBeforeFirstAppend => "add:before_first_append",
            KillPoint::AddMidAppend => "add:mid_append",
            KillPoint::OverwriteAfterRemovalAppend => "overwrite:after_removal_append",
            KillPoint::AddAfterSecondAppend => "add:after_second_append",
            KillPoint::AddAfterAppendBeforeCommit => "add:after_append_before_commit",
            KillPoint::AddAfterCommitRecord => "add:after_commit_record",
            KillPoint::AddAfterCommitBeforeApply => "add:after_commit_before_apply",
            KillPoint::AddAfterApply => "add:after_apply",
            KillPoint::AddAfterFailedCommit => "add:after_failed_commit",
            KillPoint::AddMidAbort => "add:mid_abort",
            KillPoint::AddAfterAbortBeforeSync => "add:after_abort_before_sync",
            KillPoint::RollAfterSeal => "roll:after_seal",
            KillPoint::RollAfterCreate => "roll:after_create",
            KillPoint::CheckpointBeforeSave => "checkpoint:before_save",
            KillPoint::SaveAfterArtefacts => "save:after_artefacts",
            KillPoint::SaveAfterDump => "save:after_dump",
            KillPoint::SaveAfterManifest => "save:after_manifest",
            KillPoint::SaveBetweenRenames => "save:between_renames",
            KillPoint::SaveAfterCommit => "save:after_commit",
            KillPoint::CheckpointAfterSaveBeforeRoll => "checkpoint:after_save_before_roll",
            KillPoint::CheckpointAfterHeader => "checkpoint:after_header",
            KillPoint::CheckpointAfterRoll => "checkpoint:after_roll",
            KillPoint::CheckpointMidDelete => "checkpoint:mid_delete",
            KillPoint::CheckpointAfterDelete => "checkpoint:after_delete",
            KillPoint::BackupAfterSync => "backup:after_sync",
            KillPoint::BackupAfterArtefacts => "backup:after_artefacts",
            KillPoint::BackupAfterManifest => "backup:after_manifest",
            KillPoint::BackupBetweenRenames => "backup:between_renames",
            KillPoint::BackupAfterCommit => "backup:after_commit",
            KillPoint::UpgradeAfterReplay => "upgrade:after_replay",
            KillPoint::UpgradeAfterCommit => "upgrade:after_commit",
            KillPoint::UpgradeAfterSegment => "upgrade:after_segment",
            KillPoint::UpgradeAfterOldRemoved => "upgrade:after_old_removed",
            KillPoint::RepairAfterQuarantine => "repair:after_quarantine",
            KillPoint::RepairAfterCut => "repair:after_cut",
            KillPoint::RepairAfterCheckpoint => "repair:after_checkpoint",
            KillPoint::AsideBeforeCopy => "aside:before_copy",
            KillPoint::AsideAfterCopy => "aside:after_copy",
            KillPoint::AsideAfterCut => "aside:after_cut",
            KillPoint::AsideBeforeMove => "aside:before_move",
            KillPoint::AsideMidMove => "aside:mid_move",
            KillPoint::AsideAfterMove => "aside:after_move",
            KillPoint::AsideAfterSync => "aside:after_sync",
            KillPoint::AsideLegacyBeforeMove => "aside:legacy_before_move",
            KillPoint::AsideLegacyAfterMove => "aside:legacy_after_move",
            KillPoint::SegmentAfterCreate => "segment:after_create",
            KillPoint::SegmentAfterHeader => "segment:after_header",
            KillPoint::PassedOverBeforeDelete => "passed_over:before_delete",
            KillPoint::PassedOverAfterDelete => "passed_over:after_delete",
            KillPoint::LockHeld => "lock:held",
            KillPoint::RemovalMidCloseUp => "removal:mid_close_up",
        }
    }

    /// The point a case names, where it names one.
    pub fn from_name(name: &str) -> Option<KillPoint> {
        KillPoint::ALL
            .iter()
            .copied()
            .find(|point| point.name() == name)
    }
}

#[cfg(debug_assertions)]
mod live {
    use super::KillPoint;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    /// The point this process aborts at, as a discriminant, or [`NONE`].
    static ARMED: AtomicUsize = AtomicUsize::new(NONE);

    /// No point, which is every process but a crash test's child.
    const NONE: usize = usize::MAX;

    /// How many more times this process goes on past the armed point.
    static PASSES: AtomicUsize = AtomicUsize::new(0);

    /// The file a kill writes before it aborts, so the parent knows the point
    /// was reached. Set once, because a process is spawned for one case.
    static MARKER: OnceLock<PathBuf> = OnceLock::new();

    /// Abort the next time this process reaches `point`, writing `marker`
    /// before it does.
    pub fn arm(point: KillPoint, marker: &Path) {
        arm_after(point, 0, marker);
    }

    /// [`arm`], once this process has gone past `point` `passes` times.
    pub fn arm_after(point: KillPoint, passes: usize, marker: &Path) {
        let _ = MARKER.set(marker.to_path_buf());
        PASSES.store(passes, Ordering::Relaxed);
        ARMED.store(point as usize, Ordering::Relaxed);
    }

    /// Stop aborting anywhere.
    pub fn disarm() {
        ARMED.store(NONE, Ordering::Relaxed);
    }

    /// Whether this process aborts at `point` this time, for a caller that
    /// has to do something before the abort, such as write half a record. An
    /// answer of `false` at the armed point is one pass of it.
    pub fn armed_at(point: KillPoint) -> bool {
        ARMED.load(Ordering::Relaxed) == point as usize
            && PASSES
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                    left.checked_sub(1)
                })
                .is_err()
    }

    /// Abort where this process is armed at `point`, and do nothing where it
    /// is not.
    ///
    /// `std::process::abort` rather than `panic!` or `exit`, so no destructor
    /// runs, no buffer is flushed and no file is closed, which is what a
    /// killed process leaves. A thread armed to pause at `point` pauses
    /// first.
    pub fn at(point: KillPoint) {
        #[cfg(any(test, feature = "pause-points"))]
        crate::panic_point::pause_at_kill(point);
        if !armed_at(point) {
            return;
        }
        if let Some(marker) = MARKER.get() {
            if let Ok(mut file) = std::fs::File::create(marker) {
                use std::io::Write;
                let _ = file.write_all(point.name().as_bytes());
                let _ = file.sync_all();
            }
        }
        std::process::abort();
    }
}

#[cfg(not(debug_assertions))]
mod live {
    use super::KillPoint;
    use std::path::Path;

    #[inline(always)]
    pub fn arm(_point: KillPoint, _marker: &Path) {}

    #[inline(always)]
    pub fn arm_after(_point: KillPoint, _passes: usize, _marker: &Path) {}

    #[inline(always)]
    pub fn disarm() {}

    #[inline(always)]
    pub fn armed_at(_point: KillPoint) -> bool {
        false
    }

    /// Pause where this thread is armed to pause at `_point`, under the
    /// `pause-points` feature, and do nothing else.
    #[inline(always)]
    pub fn at(_point: KillPoint) {
        #[cfg(any(test, feature = "pause-points"))]
        crate::panic_point::pause_at_kill(_point);
    }
}

pub use live::{arm, arm_after, armed_at, at, disarm};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_point_is_named_once_and_reads_back() {
        let mut names: Vec<&str> = KillPoint::ALL.iter().map(|p| p.name()).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "two points share a name");
        for (index, point) in KillPoint::ALL.iter().enumerate() {
            assert_eq!(*point as usize, index, "the table is in discriminant order");
            assert_eq!(KillPoint::from_name(point.name()), Some(*point));
        }
        assert_eq!(KillPoint::from_name("add:nowhere"), None);
    }

    #[test]
    fn a_process_that_is_not_armed_reaches_every_point() {
        // The whole table, on the thread this test runs on, with nothing
        // armed. Reaching one of them would abort the run rather than fail
        // it, so a pass here is the assertion.
        disarm();
        for point in KillPoint::ALL {
            assert!(!armed_at(*point));
            at(*point);
        }
    }
}
