//! Every lock on `Collection` and its spaces, with its place in the declared
//! order.
//!
//! # What this is for
//!
//! The type declares an acquisition order and one further rule, that the same
//! guard is never taken twice on one thread. This module makes both a debug
//! assertion rather than a convention.
//!
//! A recursive read is not a deadlock on its own. It becomes one when a writer
//! queues between the two acquisitions, because the standard library queues
//! readers behind a waiting writer, so a single threaded test passes on a build
//! that carries one. The assertion fires on the second acquisition itself, with
//! no writer and no scheduling, so an ordinary `pytest tests` on a debug build
//! reaches it.
//!
//! It catches order inversion too, which is a property of two call paths rather
//! than of one function.
//!
//! # What it costs
//!
//! In release, nothing. The rank is a field that exists only under
//! `debug_assertions`, the tracked types are `#[repr(transparent)]` over the
//! standard ones there, the guards have no `Drop` of their own, and every
//! registry call is behind `#[cfg(debug_assertions)]`.
//! `tests::a_tracked_lock_is_the_size_of_the_lock_it_wraps` asserts the
//! sizes, and it is not gated on `debug_assertions`, so it runs on a release
//! build too. The two assertion messages below, and the names they print,
//! are absent from a release artefact, so the whole body is gone rather than
//! merely unreachable.
//!
//! In debug, one byte and its padding per lock, one thread local access, a
//! scan of at most a few dozen entries and a push per acquisition, against a
//! lock acquisition that already costs an atomic.
//!
//! # Why the rank is a field and not a const generic
//!
//! A const generic would put the rank in the type beside the field's
//! declaration and cost no memory at all. A collection holding several spaces
//! cannot do that, because every space's index guard sits at the same place
//! in the order relative to the collection's own locks and at a different
//! place relative to the other spaces', so the rank has to carry the space's
//! position, which is decided when the collection is built. The field is
//! compiled out of a release build, so the memory cost is a debug build's
//! alone.
//!
//! # Why a field added later cannot bypass it
//!
//! `clippy.toml` disallows `std::sync::RwLock` and `std::sync::Mutex` by name,
//! and the lint gate runs `-D warnings`, so a bare lock anywhere in the crate
//! fails the build. `flusher` here, and `pq` and `graph` in zeusdb-vector-core,
//! legitimately hold one and carry a module level allow that says why. This
//! file carries one because it is where the wrapping happens.
//!
//! # What it tracks
//!
//! Guards currently held, on the thread that holds them. Two sequential
//! acquisitions are not a nested hold, so a read taken inside a match guard and
//! again in the arm is two acquisitions rather than one, because a match guard
//! is its own temporary scope.
//!
//! The held set is per thread, so a guard held across a rayon fork is invisible
//! to the workers, which is correct: the rule the order encodes is about one
//! thread's own acquisitions.

#![allow(clippy::disallowed_types)]

use std::sync::{LockResult, Mutex, PoisonError, RwLock};

/// The declared acquisition order, as a rank per lock.
///
/// **Ascending is earlier.** A thread may take a lock only when every lock it
/// already holds has a smaller rank, so the numbers here are the order
/// `Collection` documents in prose, written down once in a form the
/// build can check.
///
/// The prose order is
///
/// ```text
/// ids < [each space's index guard, then its codes guard,
///        in the order the spaces were declared]
///     < vector_metadata < columns < training_ids < metadata
///     < id_counter < vector_count
/// ```
///
/// `writers` sits above all of them because the mutating Python entry points
/// take it before any guard and no internal helper takes it at all.
///
/// The spaces sit in one block between the record set and the storage maps,
/// each at a stride of two ranks, so a search over several spaces takes every
/// space's guards after the id store and before the metadata, which is the
/// shape a search over one space already has. A space's position in the block
/// is its position in the collection's declaration, and two spaces' guards are
/// therefore ordered against each other, which is what lets the registry see
/// an inversion between them.
///
/// Each space's `rerank_calibration` and `training_completed_at`, and the
/// collection's `created_at`, are leaves. The prose says they are never held
/// together with any other guard, which is stronger than a rank can express,
/// so they rank below every guard that is not a leaf: any such guard may be
/// held while one of them is taken, and none may be taken while one of them
/// is held. That is the weaker half of the claim, and it is the half a rank
/// can state without inventing a rule the code has not agreed to. The other
/// leaves rank below them, in this order: `generated_ids`, the journal sink,
/// which is taken under `writers` on the mutation paths and under the
/// dictionary's guard for an interning, `journal_sequence` and `lineage`.
pub mod order {
    /// The mutation lock, taken by a Python entry point before any guard.
    pub const WRITERS: u8 = 0;
    /// The id store, being the record set and the live set, one structure
    /// under one guard.
    pub const IDS: u8 = 1;

    /// Spaces the order has ranks for, at least as many as a collection may
    /// hold. Each takes two ranks in the block below and two among the leaves.
    pub const MAX_SPACES: usize = 4;
    const SPACE_BASE: u8 = 2;
    const SPACE_STRIDE: u8 = 2;

    /// The guard over a space's index, being the graph of a dense space and
    /// the postings of a sparse one, for the space at `space` in the
    /// declaration.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a space's index, below MAX_SPACES, 4"
    )]
    pub const fn space_index(space: usize) -> u8 {
        SPACE_BASE + (space as u8) * SPACE_STRIDE
    }

    /// The guard over a dense space's code store or a sparse space's term
    /// dictionary, taken after its index.
    pub const fn space_codes(space: usize) -> u8 {
        space_index(space) + 1
    }

    #[expect(clippy::cast_possible_truncation, reason = "MAX_SPACES, 4")]
    const AFTER_SPACES: u8 = SPACE_BASE + (MAX_SPACES as u8) * SPACE_STRIDE;
    pub const VECTOR_METADATA: u8 = AFTER_SPACES;
    pub const COLUMNS: u8 = AFTER_SPACES + 1;
    pub const TRAINING_IDS: u8 = AFTER_SPACES + 2;
    pub const METADATA: u8 = AFTER_SPACES + 3;
    pub const ID_COUNTER: u8 = AFTER_SPACES + 4;
    pub const VECTOR_COUNT: u8 = AFTER_SPACES + 5;

    const LEAF_BASE: u8 = AFTER_SPACES + 6;

    /// A leaf. The rerank calibration of the dense space at `space`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a space's index, below MAX_SPACES, 4"
    )]
    pub const fn space_calibration(space: usize) -> u8 {
        LEAF_BASE + (space as u8) * 2
    }

    /// A leaf. When the dense space at `space` fitted its codebook or its
    /// scales.
    pub const fn space_trained_at(space: usize) -> u8 {
        space_calibration(space) + 1
    }

    #[expect(clippy::cast_possible_truncation, reason = "MAX_SPACES, 4")]
    const AFTER_LEAVES: u8 = LEAF_BASE + (MAX_SPACES as u8) * 2;
    /// A leaf.
    pub const CREATED_AT: u8 = AFTER_LEAVES;
    /// A leaf, taken by `generate_id`, `follow_generated_id`, `generated_ids`
    /// and `set_generated_ids`, and held across nothing.
    pub const GENERATED_IDS: u8 = AFTER_LEAVES + 1;
    /// A leaf below every rank but `JOURNAL_SEQUENCE` and `LINEAGE`. The sink
    /// a mutation hands its record to, taken with `writers` held and nothing
    /// else on the mutation paths and with the text layer's dictionary guard
    /// held for an interning, so any guard but those two may be held while it
    /// is taken, and none but those two may be taken under it.
    pub const JOURNAL: u8 = AFTER_LEAVES + 2;
    /// A leaf. The sequence the checkpoint in the collection's directory
    /// holds, written by a checkpoint under `writers` and read by the save
    /// that writes the manifest naming it.
    pub const JOURNAL_SEQUENCE: u8 = AFTER_LEAVES + 3;
    /// A leaf. The generation, snapshot and parent of the directory the
    /// collection last committed or read, written by a save after its
    /// commit and by a load, and read by the save that writes the next
    /// manifest and by a caller asking for the collection's identity.
    pub const LINEAGE: u8 = AFTER_LEAVES + 4;

    /// The first space's four ranks, by the names the collection's
    /// documentation uses for them.
    pub const HNSW: u8 = space_index(0);
    pub const PQ_CODES: u8 = space_codes(0);
    pub const RERANK_CALIBRATION: u8 = space_calibration(0);
    pub const TRAINING_COMPLETED_AT: u8 = space_trained_at(0);

    /// The largest rank declared above.
    ///
    /// `every_declared_rank_is_named` walks up to this and checks that one past
    /// it is unnamed, so adding a rank without naming it fails there rather than
    /// silently reporting the fallback.
    ///
    /// Compiled under `cfg(test)` alone, because the test is its only reader and
    /// a release build otherwise warns that it is never used.
    #[cfg(test)]
    pub const HIGHEST: u8 = LINEAGE;

    /// Which space a rank in the space block or the leaf block belongs to,
    /// and which of its guards it is. `None` for a collection rank.
    #[cfg(debug_assertions)]
    pub(super) fn space_of(rank: u8) -> Option<(usize, &'static str)> {
        if (SPACE_BASE..AFTER_SPACES).contains(&rank) {
            let offset = rank - SPACE_BASE;
            // The second guard holds the codes of a dense space and the
            // term dictionary of a sparse one.
            let which = if offset.is_multiple_of(SPACE_STRIDE) {
                "index"
            } else {
                "codes or terms"
            };
            return Some(((offset / SPACE_STRIDE) as usize, which));
        }
        if (LEAF_BASE..AFTER_LEAVES).contains(&rank) {
            let offset = rank - LEAF_BASE;
            let which = if offset.is_multiple_of(2) {
                "rerank_calibration"
            } else {
                "training_completed_at"
            };
            return Some(((offset / 2) as usize, which));
        }
        None
    }
}

/// How a rank names itself in an assertion a developer reads.
///
/// A `const` cannot carry a name, so this is the one place the numbers and the
/// field names are paired. A rank with no name here is a rank nobody declared,
/// which is why the fallback says so rather than printing the number alone.
#[cfg(debug_assertions)]
fn name_of(rank: u8) -> String {
    let fixed = match rank {
        order::WRITERS => Some("writers"),
        order::IDS => Some("ids"),
        order::VECTOR_METADATA => Some("vector_metadata"),
        order::COLUMNS => Some("columns"),
        order::TRAINING_IDS => Some("training_ids"),
        order::METADATA => Some("metadata"),
        order::ID_COUNTER => Some("id_counter"),
        order::VECTOR_COUNT => Some("vector_count"),
        order::CREATED_AT => Some("created_at"),
        order::GENERATED_IDS => Some("generated_ids"),
        order::JOURNAL => Some("journal"),
        order::JOURNAL_SEQUENCE => Some("journal_sequence"),
        order::LINEAGE => Some("lineage"),
        _ => None,
    };
    if let Some(name) = fixed {
        return name.to_string();
    }
    match order::space_of(rank) {
        Some((space, which)) => format!("space {}'s {} guard", space, which),
        None => "a lock with no declared place in the order".to_string(),
    }
}

// ============================================================================
// THE REGISTRY
// ============================================================================

// What this thread holds, innermost last. A `Vec` rather than a bitset because
// the assertion has to name what is already held, and because a few dozen
// entries scanned linearly is cheaper than anything cleverer at this size.
#[cfg(debug_assertions)]
thread_local! {
    static HELD: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Record that this thread is taking `rank`, asserting it may.
///
/// Called **before** the acquisition rather than after, so a recursive read
/// fails the assertion instead of blocking on the writer that would have turned
/// it into a deadlock. Registering a lock the thread then waits for is exactly
/// right for that purpose: what the set answers is "what would this thread be
/// holding", and a pending acquisition is already committed.
#[cfg(debug_assertions)]
fn enter(rank: u8) {
    let _ = HELD.try_with(|held| {
        let mut held = held.borrow_mut();
        assert!(
            !held.contains(&rank),
            "this thread already holds {}, and taking the same guard twice on one \
             thread is forbidden even for reads. The standard library queues readers \
             behind a waiting writer, so the second acquisition blocks forever the \
             moment a writer lands between them. Held: {:?}",
            name_of(rank),
            held.iter().map(|&r| name_of(r)).collect::<Vec<_>>()
        );
        if let Some(&blocking) = held.iter().find(|&&other| other > rank) {
            panic!(
                "this thread holds {} and is taking {}, which inverts the declared \
                 lock order. Held: {:?}",
                name_of(blocking),
                name_of(rank),
                held.iter().map(|&r| name_of(r)).collect::<Vec<_>>()
            );
        }
        held.push(rank);
    });
}

/// Record that this thread has let `rank` go.
///
/// Removes by value rather than popping, because a struct holding several
/// guards drops its fields in declaration order, which is the order they were
/// acquired in. So the releases are first in first out and a stack would
/// mispair them.
///
/// Asserts nothing. It runs from `Drop`, which may be running inside an unwind
/// from the assertion above, and a panic there aborts the process.
#[cfg(debug_assertions)]
fn leave(rank: u8) {
    let _ = HELD.try_with(|held| {
        let mut held = held.borrow_mut();
        if let Some(at) = held.iter().rposition(|&other| other == rank) {
            held.remove(at);
        }
    });
}

/// What this thread holds, by name, for a test that wants to assert on it.
#[cfg(all(test, debug_assertions))]
pub(crate) fn held_now() -> Vec<String> {
    HELD.try_with(|held| held.borrow().iter().map(|&r| name_of(r)).collect())
        .unwrap_or_default()
}

// ============================================================================
// THE WAIT A TEST SEES
// ============================================================================

/// Where a thread stands at a wait, for a test's wait hook: `Begins` once
/// an acquisition has found its lock held by another thread and before it
/// waits, and `Ends` once it has taken the lock after waiting.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    Begins,
    Ends,
}

/// What a test sets for this thread's waits to call, with the lock's name
/// where the build keeps ranks and an empty name where it does not.
#[cfg(test)]
pub(crate) type WaitHook = Box<dyn FnMut(&str, Wait)>;

// What this thread's waits call, where a test set it. A thread whose
// acquisition finds its lock free calls nothing, so the hook hears a wait
// only where another thread holds the lock. Nothing outside the tests sees
// it.
#[cfg(test)]
thread_local! {
    pub(crate) static WAIT_HOOK: std::cell::RefCell<Option<WaitHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Set this thread's wait hook to call `heard` with the name of each lock
/// it finds held, as it begins to wait.
#[cfg(test)]
pub(crate) fn on_wait(mut heard: impl FnMut(&str) + 'static) {
    WAIT_HOOK.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move |name, wait| {
            if wait == Wait::Begins {
                heard(name);
            }
        }));
    });
}

/// The name a wait hook hears for the lock the registry calls `name`, which
/// is empty in a build that keeps no ranks.
#[cfg(test)]
pub(crate) fn lock_name(name: &str) -> String {
    if cfg!(debug_assertions) {
        name.to_string()
    } else {
        String::new()
    }
}

/// Call this thread's wait hook, where a test set one and it is not
/// already running on this thread.
#[cfg(test)]
fn waits(name: &str, wait: Wait) {
    let _ = WAIT_HOOK.try_with(|hook| {
        if let Ok(mut hook) = hook.try_borrow_mut() {
            if let Some(hook) = hook.as_mut() {
                hook(name, wait);
            }
        }
    });
}

/// The standard lock's own acquisition through `$take`, being `read`,
/// `write` or `lock`. In the tests alone it tries `$try` first, and where
/// another thread holds the lock it calls this thread's wait hook before it
/// waits and once it has taken the lock; see `WAIT_HOOK`. Every other
/// build compiles the acquisition as written.
#[cfg(not(test))]
macro_rules! acquire {
    ($lock:expr, $take:ident, $try:ident) => {
        $lock.inner.$take()
    };
}
#[cfg(test)]
macro_rules! acquire {
    ($lock:expr, $take:ident, $try:ident) => {
        match $lock.inner.$try() {
            Ok(guard) => Ok(guard),
            Err(std::sync::TryLockError::Poisoned(poison)) => Err(poison),
            Err(std::sync::TryLockError::WouldBlock) => {
                let name = $lock.wait_name();
                waits(&name, Wait::Begins);
                let taken = $lock.inner.$take();
                waits(&name, Wait::Ends);
                taken
            }
        }
    };
}

// ============================================================================
// THE LOCKS
// ============================================================================

/// An `RwLock` that knows its place in the declared order.
///
/// The rank is given at construction, beside the field's initialiser, and it
/// exists only in a build that checks it.
#[cfg_attr(not(debug_assertions), repr(transparent))]
pub struct RwLockAt<T> {
    inner: RwLock<T>,
    #[cfg(debug_assertions)]
    rank: u8,
}

impl<T> RwLockAt<T> {
    pub const fn new(rank: u8, value: T) -> Self {
        #[cfg(not(debug_assertions))]
        let _ = rank;
        RwLockAt {
            inner: RwLock::new(value),
            #[cfg(debug_assertions)]
            rank,
        }
    }

    pub fn read(&self) -> LockResult<ReadGuard<'_, T>> {
        #[cfg(debug_assertions)]
        enter(self.rank);
        match acquire!(self, read, try_read) {
            Ok(guard) => Ok(ReadGuard {
                inner: guard,
                #[cfg(debug_assertions)]
                rank: self.rank,
            }),
            Err(poison) => Err(PoisonError::new(ReadGuard {
                inner: poison.into_inner(),
                #[cfg(debug_assertions)]
                rank: self.rank,
            })),
        }
    }

    pub fn write(&self) -> LockResult<WriteGuard<'_, T>> {
        #[cfg(debug_assertions)]
        enter(self.rank);
        match acquire!(self, write, try_write) {
            Ok(guard) => Ok(WriteGuard {
                inner: guard,
                #[cfg(debug_assertions)]
                rank: self.rank,
            }),
            Err(poison) => Err(PoisonError::new(WriteGuard {
                inner: poison.into_inner(),
                #[cfg(debug_assertions)]
                rank: self.rank,
            })),
        }
    }

    /// The read guard where the lock is free to read now, taken without
    /// waiting, and `None` where a writer holds it or a panic poisoned it.
    ///
    /// Held to the order and to the rule against a second acquisition as
    /// `read` is, since the guard it returns is held the same way, and a
    /// refusal leaves the held set as it found it.
    pub fn try_read(&self) -> Option<ReadGuard<'_, T>> {
        #[cfg(debug_assertions)]
        enter(self.rank);
        match self.inner.try_read() {
            Ok(guard) => Some(ReadGuard {
                inner: guard,
                #[cfg(debug_assertions)]
                rank: self.rank,
            }),
            Err(_) => {
                #[cfg(debug_assertions)]
                leave(self.rank);
                None
            }
        }
    }

    /// The name a test's wait hook hears for this lock.
    #[cfg(test)]
    fn wait_name(&self) -> String {
        #[cfg(debug_assertions)]
        let name = name_of(self.rank);
        #[cfg(not(debug_assertions))]
        let name = String::new();
        name
    }
}

/// A `Mutex` that knows its place in the declared order.
#[cfg_attr(not(debug_assertions), repr(transparent))]
pub struct MutexAt<T> {
    inner: Mutex<T>,
    #[cfg(debug_assertions)]
    rank: u8,
}

impl<T> MutexAt<T> {
    pub const fn new(rank: u8, value: T) -> Self {
        #[cfg(not(debug_assertions))]
        let _ = rank;
        MutexAt {
            inner: Mutex::new(value),
            #[cfg(debug_assertions)]
            rank,
        }
    }

    pub fn lock(&self) -> LockResult<Locked<'_, T>> {
        #[cfg(debug_assertions)]
        enter(self.rank);
        match acquire!(self, lock, try_lock) {
            Ok(guard) => Ok(Locked {
                inner: guard,
                #[cfg(debug_assertions)]
                rank: self.rank,
            }),
            Err(poison) => Err(PoisonError::new(Locked {
                inner: poison.into_inner(),
                #[cfg(debug_assertions)]
                rank: self.rank,
            })),
        }
    }

    /// The guard where the lock is free now, taken without waiting, and
    /// `None` where another thread holds it or a panic poisoned it. Held to
    /// the order as `lock` is, and a refusal leaves the held set as it found
    /// it.
    pub fn try_lock(&self) -> Option<Locked<'_, T>> {
        #[cfg(debug_assertions)]
        enter(self.rank);
        match self.inner.try_lock() {
            Ok(guard) => Some(Locked {
                inner: guard,
                #[cfg(debug_assertions)]
                rank: self.rank,
            }),
            Err(_) => {
                #[cfg(debug_assertions)]
                leave(self.rank);
                None
            }
        }
    }

    /// The name a test's wait hook hears for this lock.
    #[cfg(test)]
    fn wait_name(&self) -> String {
        #[cfg(debug_assertions)]
        let name = name_of(self.rank);
        #[cfg(not(debug_assertions))]
        let name = String::new();
        name
    }
}

// ============================================================================
// THE GUARDS
// ============================================================================

/// Declare one guard type, its dereference and its release.
///
/// Three guards differing only in the standard type they wrap. Written out
/// three times it is the same forty lines three times over, and the part that
/// has to be identical between them is exactly the part a macro makes
/// identical.
macro_rules! guard {
    ($name:ident, $inner:ident) => {
        /// A guard that removes its lock's rank from the held set when it is
        /// dropped.
        ///
        /// In release it is a `#[repr(transparent)]` wrapper with no `Drop` of
        /// its own, so it is the standard guard by another name and the
        /// standard guard's own release is all that runs.
        #[cfg_attr(not(debug_assertions), repr(transparent))]
        pub struct $name<'a, T> {
            inner: std::sync::$inner<'a, T>,
            #[cfg(debug_assertions)]
            rank: u8,
        }

        impl<T> std::ops::Deref for $name<'_, T> {
            type Target = T;
            #[inline]
            fn deref(&self) -> &T {
                &self.inner
            }
        }

        #[cfg(debug_assertions)]
        impl<T> Drop for $name<'_, T> {
            fn drop(&mut self) {
                leave(self.rank);
            }
        }
    };
}

/// The mutable half, for the two guards that hand out `&mut`.
///
/// Separate from [`guard`] rather than a flag inside it, because a macro cannot
/// match on a captured `literal` fragment and the shapes that work around that
/// read worse than two invocations do.
macro_rules! guard_mut {
    ($name:ident) => {
        impl<T> std::ops::DerefMut for $name<'_, T> {
            #[inline]
            fn deref_mut(&mut self) -> &mut T {
                &mut self.inner
            }
        }
    };
}

guard!(ReadGuard, RwLockReadGuard);
guard!(WriteGuard, RwLockWriteGuard);
guard!(Locked, MutexGuard);

guard_mut!(WriteGuard);
guard_mut!(Locked);

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::disallowed_types)]

    use super::*;
    use std::sync::{RwLockReadGuard, RwLockWriteGuard};

    /// In release the wrapper is the standard lock's size, so the rank costs
    /// no memory. In debug the rank is one byte, and what it costs is that
    /// byte and its padding.
    #[test]
    fn a_tracked_lock_is_the_size_of_the_lock_it_wraps() {
        let lock_extra =
            std::mem::size_of::<RwLockAt<Vec<u8>>>() - std::mem::size_of::<RwLock<Vec<u8>>>();
        let mutex_extra = std::mem::size_of::<MutexAt<()>>() - std::mem::size_of::<Mutex<()>>();
        let read_extra = std::mem::size_of::<ReadGuard<'_, Vec<u8>>>()
            - std::mem::size_of::<RwLockReadGuard<'_, Vec<u8>>>();
        let write_extra = std::mem::size_of::<WriteGuard<'_, Vec<u8>>>()
            - std::mem::size_of::<RwLockWriteGuard<'_, Vec<u8>>>();
        let extras = [lock_extra, mutex_extra, read_extra, write_extra];
        if cfg!(debug_assertions) {
            assert!(
                extras.iter().all(|&extra| (1..=8).contains(&extra)),
                "debug adds one byte and its padding, and added {:?}",
                extras
            );
        } else {
            assert_eq!(extras, [0, 0, 0, 0]);
        }
    }

    /// A try takes a free lock as a wait would, and gives `None` without
    /// waiting where another thread holds the lock or a panic poisoned it,
    /// leaving this thread's held set as it found it.
    #[test]
    fn a_try_takes_a_free_lock_and_refuses_a_held_or_poisoned_one() {
        let lock: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 5);
        let mutex: MutexAt<u32> = MutexAt::new(order::VECTOR_COUNT, 6);
        assert_eq!(lock.try_read().map(|guard| *guard), Some(5));
        assert_eq!(mutex.try_lock().map(|guard| *guard), Some(6));

        let (lock_ref, mutex_ref) = (&lock, &mutex);
        std::thread::scope(|scope| {
            let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                let _write = lock_ref.write().unwrap();
                let _locked = mutex_ref.lock().unwrap();
                held_tx.send(()).unwrap();
                done_rx.recv().unwrap();
            });
            held_rx.recv().unwrap();
            assert!(lock.try_read().is_none(), "a writer holds the lock");
            assert!(mutex.try_lock().is_none(), "another thread holds the mutex");
            #[cfg(debug_assertions)]
            assert!(held_now().is_empty());
            done_tx.send(()).unwrap();
        });

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _write = lock.write().unwrap();
            let _locked = mutex.lock().unwrap();
            panic!("a panic under both guards");
        }));
        assert!(poisoned.is_err());
        assert!(lock.try_read().is_none(), "a panic poisoned the lock");
        assert!(mutex.try_lock().is_none(), "a panic poisoned the mutex");
        #[cfg(debug_assertions)]
        assert!(held_now().is_empty());
    }

    /// An acquisition that finds its lock held by another thread calls this
    /// thread's wait hook with the lock's name before it waits and once it
    /// has taken the lock, and an acquisition of a free lock calls nothing.
    #[test]
    fn a_wait_hook_hears_a_wait_on_a_lock_another_thread_holds() {
        let lock: RwLockAt<u32> = RwLockAt::new(order::IDS, 7);
        let mutex: MutexAt<u32> = MutexAt::new(order::WRITERS, 8);
        let limit = std::time::Duration::from_secs(20);
        let (lock_ref, mutex_ref) = (&lock, &mutex);
        std::thread::scope(|scope| {
            let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
            let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
            // The mutex first, in the declared order, and let go first, so
            // the waiter finds it free once the write lets the read through.
            let holder = scope.spawn(move || {
                let locked = mutex_ref.lock().unwrap();
                let write = lock_ref.write().unwrap();
                held_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                drop(locked);
                drop(write);
            });
            held_rx.recv_timeout(limit).expect("the holder takes both");

            let (heard_tx, heard) = std::sync::mpsc::channel::<(String, Wait)>();
            let waiter = scope.spawn(move || {
                WAIT_HOOK.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move |name, wait| {
                        let _ = heard_tx.send((name.to_string(), wait));
                    }));
                });
                let read = *lock_ref.read().unwrap();
                let locked = *mutex_ref.lock().unwrap();
                // Both are free now, so these call nothing.
                let read_again = *lock_ref.read().unwrap();
                let locked_again = *mutex_ref.lock().unwrap();
                WAIT_HOOK.with(|hook| *hook.borrow_mut() = None);
                (read, locked, (read_again, locked_again))
            });
            let named = |name: &str| if cfg!(debug_assertions) { name } else { "" }.to_string();
            assert_eq!(
                heard.recv_timeout(limit).expect("the read waits"),
                (named("ids"), Wait::Begins)
            );
            assert!(
                !waiter.is_finished(),
                "the read waits while the write is held"
            );
            go_tx.send(()).unwrap();
            holder.join().unwrap();
            assert_eq!(waiter.join().unwrap(), (7, 8, (7, 8)));
            let rest: Vec<(String, Wait)> = heard.try_iter().collect();
            assert_eq!(
                rest,
                [(named("ids"), Wait::Ends)],
                "the read ended its wait, and the free acquisitions called nothing"
            );
        });
    }

    /// A second read on one thread is refused, which is the whole point.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "taking the same guard twice on one thread")]
    fn a_second_read_on_one_thread_is_refused() {
        let lock: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 7);
        let _first = lock.read().unwrap();
        let _second = lock.read().unwrap();
    }

    /// And the same for a write under a read.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "taking the same guard twice on one thread")]
    fn a_write_under_a_read_of_the_same_lock_is_refused() {
        let lock: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 7);
        let _first = lock.read().unwrap();
        let _second = lock.write().unwrap();
    }

    /// Two locks taken out of the declared order are refused.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "inverts the declared lock order")]
    fn taking_a_lower_lock_under_a_higher_one_is_refused() {
        let columns: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 1);
        let ids: RwLockAt<u32> = RwLockAt::new(order::IDS, 2);
        let _held = columns.read().unwrap();
        let _inverted = ids.read().unwrap();
    }

    /// Two spaces' index guards are ordered by the spaces' declaration, so
    /// taking the second space's before the first's is an inversion the
    /// registry sees.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "inverts the declared lock order")]
    fn taking_the_second_space_before_the_first_is_refused() {
        let first: RwLockAt<u32> = RwLockAt::new(order::space_index(0), 1);
        let second: RwLockAt<u32> = RwLockAt::new(order::space_index(1), 2);
        let _held = second.read().unwrap();
        let _inverted = first.read().unwrap();
    }

    /// Two spaces' guards at the same place in their own blocks are distinct
    /// ranks, so a search over both takes both without tripping the
    /// recursion check, and both sit between the record set and the storage
    /// maps.
    #[test]
    #[cfg(debug_assertions)]
    fn two_spaces_in_declaration_order_are_allowed_between_the_store_and_the_metadata() {
        let ids: RwLockAt<u32> = RwLockAt::new(order::IDS, 0);
        let first: RwLockAt<u32> = RwLockAt::new(order::space_index(0), 1);
        let first_codes: RwLockAt<u32> = RwLockAt::new(order::space_codes(0), 1);
        let second: RwLockAt<u32> = RwLockAt::new(order::space_index(1), 2);
        let vector_metadata: RwLockAt<u32> = RwLockAt::new(order::VECTOR_METADATA, 3);
        {
            let _a = ids.read().unwrap();
            let _b = first.read().unwrap();
            let _c = first_codes.read().unwrap();
            let _d = second.read().unwrap();
            let _e = vector_metadata.read().unwrap();
            assert_eq!(
                held_now(),
                vec![
                    "ids",
                    "space 0's index guard",
                    "space 0's codes or terms guard",
                    "space 1's index guard",
                    "vector_metadata"
                ]
            );
        }
        assert!(held_now().is_empty());
    }

    /// Every space's ranks are distinct, in declaration order, and inside
    /// the block the collection's own ranks leave for them.
    #[test]
    fn the_space_ranks_are_distinct_and_sit_in_their_block() {
        let mut seen = Vec::new();
        for space in 0..order::MAX_SPACES {
            for rank in [
                order::space_index(space),
                order::space_codes(space),
                order::space_calibration(space),
                order::space_trained_at(space),
            ] {
                assert!(!seen.contains(&rank), "rank {} declared twice", rank);
                seen.push(rank);
            }
            assert!(order::space_index(space) > order::IDS);
            assert!(order::space_codes(space) < order::VECTOR_METADATA);
            assert!(order::space_calibration(space) > order::VECTOR_COUNT);
            assert!(order::space_trained_at(space) < order::CREATED_AT);
            if space > 0 {
                assert!(order::space_index(space) > order::space_codes(space - 1));
            }
        }
        assert_eq!(order::HNSW, order::space_index(0));
        assert_eq!(order::PQ_CODES, order::space_codes(0));
    }

    /// Two locks in the declared order are allowed, and both are released.
    #[test]
    #[cfg(debug_assertions)]
    fn the_declared_order_is_allowed_and_the_set_empties() {
        let ids: RwLockAt<u32> = RwLockAt::new(order::IDS, 1);
        let columns: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 2);
        {
            let first = ids.read().unwrap();
            let second = columns.write().unwrap();
            assert_eq!(*first, 1);
            assert_eq!(*second, 2);
            assert_eq!(held_now(), vec!["ids", "columns"]);
        }
        assert!(held_now().is_empty());
        // And the first lock again, so a release really did happen rather
        // than the first block merely ending.
        let _again = ids.read().unwrap();
        assert_eq!(held_now(), vec!["ids"]);
    }

    /// Guards dropped in acquisition order are paired correctly.
    ///
    /// A struct holding several guards drops its fields in declaration order,
    /// which is the order they were taken in, so the releases are first in
    /// first out. A stack would pop the wrong entry and leave the set wrong for
    /// every later acquisition on that thread.
    #[test]
    #[cfg(debug_assertions)]
    fn guards_released_in_acquisition_order_pair_correctly() {
        let ids: RwLockAt<u32> = RwLockAt::new(order::IDS, 1);
        let vector_metadata: RwLockAt<u32> = RwLockAt::new(order::VECTOR_METADATA, 2);
        let columns: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 3);

        let first = ids.write().unwrap();
        let second = vector_metadata.write().unwrap();
        let third = columns.write().unwrap();
        assert_eq!(held_now(), vec!["ids", "vector_metadata", "columns"]);
        drop(first);
        assert_eq!(held_now(), vec!["vector_metadata", "columns"]);
        drop(second);
        drop(third);
        assert!(held_now().is_empty());
    }

    /// The set is per thread, so one thread's hold does not bind another's.
    #[test]
    #[cfg(debug_assertions)]
    fn the_held_set_is_per_thread() {
        let lock: RwLockAt<u32> = RwLockAt::new(order::COLUMNS, 9);
        let _held = lock.read().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(held_now().is_empty());
                let _theirs = lock.read().unwrap();
                assert_eq!(held_now(), vec!["columns"]);
            });
        });
        assert_eq!(held_now(), vec!["columns"]);
    }

    /// Every declared rank has a name, so no assertion prints a bare number.
    #[test]
    #[cfg(debug_assertions)]
    fn every_declared_rank_is_named() {
        for rank in 0..=order::HIGHEST {
            assert_ne!(
                name_of(rank),
                "a lock with no declared place in the order",
                "rank {} has no name",
                rank
            );
        }
        assert_eq!(
            name_of(order::HIGHEST + 1),
            "a lock with no declared place in the order"
        );
    }
}
