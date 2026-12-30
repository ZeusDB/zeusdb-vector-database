//! The read-write lock inside each lock of an index and of its codec.
//!
//! On macOS it is the lock of [`in_line`], and on every other system the
//! standard one. The engine makes the same calls on both, and in both a reader
//! waits behind a writer that came first.
//!
//! `clippy.toml` disallows the standard locks by name. This module holds them for
//! the wrappers in `zeusdb_vector_hnsw::locks` and for `PQ`.
#![allow(clippy::disallowed_types)]

#[cfg(target_os = "macos")]
pub use in_line::{RwLock, RwLockReadGuard, RwLockWriteGuard};
#[cfg(not(target_os = "macos"))]
pub use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// A read-write lock whose waiting threads stand in line.
///
/// Each wait is on a condition variable that is made for it. A thread can wait
/// in a forked child as it does in the parent.
#[cfg(any(target_os = "macos", test))]
#[cfg_attr(not(target_os = "macos"), allow(unreachable_pub))]
mod in_line {
    use crate::process::Process;
    use std::collections::VecDeque;
    use std::ops::{Deref, DerefMut};
    use std::sync::atomic::{fence, AtomicUsize, Ordering};
    use std::sync::{
        Arc, Condvar, LockResult, Mutex, MutexGuard, PoisonError, TryLockError, TryLockResult,
    };

    /// The standard lock, of which only the calls that never wait are used, and
    /// the line in front of it.
    pub struct RwLock<T> {
        inner: std::sync::RwLock<T>,
        line: Line,
    }

    impl<T> RwLock<T> {
        pub const fn new(value: T) -> Self {
            Self {
                inner: std::sync::RwLock::new(value),
                line: Line {
                    length: AtomicUsize::new(0),
                    waiters: Mutex::new(VecDeque::new()),
                },
            }
        }

        pub fn read(&self) -> LockResult<RwLockReadGuard<'_, T>> {
            let taken = self.line.take(false, || self.inner.try_read());
            map(taken, |inner| self.reading(inner))
        }

        pub fn write(&self) -> LockResult<RwLockWriteGuard<'_, T>> {
            let taken = self.line.take(true, || self.inner.try_write());
            map(taken, |inner| self.writing(inner))
        }

        /// The read guard without a wait. A thread in line goes first.
        pub fn try_read(&self) -> TryLockResult<RwLockReadGuard<'_, T>> {
            let taken = self.line.take_now(|| self.inner.try_read());
            let taken = taken.ok_or(TryLockError::WouldBlock)?;
            Ok(map(taken, |inner| self.reading(inner))?)
        }

        /// The write guard without a wait. A thread in line goes first.
        pub fn try_write(&self) -> TryLockResult<RwLockWriteGuard<'_, T>> {
            let taken = self.line.take_now(|| self.inner.try_write());
            let taken = taken.ok_or(TryLockError::WouldBlock)?;
            Ok(map(taken, |inner| self.writing(inner))?)
        }

        fn reading<'a>(
            &'a self,
            inner: std::sync::RwLockReadGuard<'a, T>,
        ) -> RwLockReadGuard<'a, T> {
            RwLockReadGuard {
                inner,
                _wake: Wake(&self.line),
            }
        }

        fn writing<'a>(
            &'a self,
            inner: std::sync::RwLockWriteGuard<'a, T>,
        ) -> RwLockWriteGuard<'a, T> {
            RwLockWriteGuard {
                inner,
                _wake: Wake(&self.line),
            }
        }
    }

    /// `taken` with its guard changed by `change`, whether or not a panic
    /// poisoned the lock.
    fn map<G, H>(taken: LockResult<G>, change: impl FnOnce(G) -> H) -> LockResult<H> {
        match taken {
            Ok(guard) => Ok(change(guard)),
            Err(poison) => Err(PoisonError::new(change(poison.into_inner()))),
        }
    }

    /// The threads that wait at one lock, in the order that they came.
    struct Line {
        /// How many there are. It changes with `waiters` locked.
        length: AtomicUsize,
        waiters: Mutex<VecDeque<Waiter>>,
    }

    /// One thread in line.
    struct Waiter {
        process: Process,
        writes: bool,
        /// What the thread waits on, for this one wait.
        turn: Arc<Condvar>,
    }

    impl Line {
        /// Take the lock through `attempt`, after a wait where another thread
        /// has it or stands in line.
        fn take<G>(&self, writes: bool, attempt: impl Fn() -> TryLockResult<G>) -> LockResult<G> {
            self.take_now(&attempt)
                .unwrap_or_else(|| self.wait(writes, attempt))
        }

        /// Take the lock through `attempt` where no thread stands in line, or
        /// give none where that takes a wait.
        fn take_now<G>(&self, attempt: impl Fn() -> TryLockResult<G>) -> Option<LockResult<G>> {
            if self.length.load(Ordering::Relaxed) > 0 {
                return None;
            }
            now(attempt())
        }

        /// Stand in line until `attempt` takes the lock. A writer makes it as
        /// the first in line, and a reader once no writer is ahead of it.
        #[cold]
        fn wait<G>(&self, writes: bool, attempt: impl Fn() -> TryLockResult<G>) -> LockResult<G> {
            let turn = Arc::new(Condvar::new());
            let mut waiters = self.waiters();
            waiters.push_back(Waiter {
                process: Process::current(),
                writes,
                turn: Arc::clone(&turn),
            });
            self.length.store(waiters.len(), Ordering::Relaxed);
            // With the fence in `wake`, either the attempt below finds the lock
            // free or the thread that lets it go finds this one in line.
            fence(Ordering::SeqCst);
            loop {
                let ahead = waiters
                    .iter()
                    .take_while(|waiter| !Arc::ptr_eq(&waiter.turn, &turn));
                let (count, writers) = ahead.fold((0, 0), |(count, writers), waiter| {
                    (count + 1, writers + usize::from(waiter.writes))
                });
                if writers == 0 && (count == 0 || !writes) {
                    if let Some(taken) = now(attempt()) {
                        waiters.remove(count);
                        self.length.store(waiters.len(), Ordering::Relaxed);
                        return taken;
                    }
                }
                waiters = turn.wait(waiters).unwrap_or_else(PoisonError::into_inner);
            }
        }

        /// Wake the thread that is first in line, and where it reads, each reader
        /// up to the next writer. The lock was let go just before.
        fn wake(&self) {
            fence(Ordering::SeqCst);
            if self.length.load(Ordering::Relaxed) == 0 {
                return;
            }
            for (at, waiter) in self.waiters().iter().enumerate() {
                if at == 0 || !waiter.writes {
                    waiter.turn.notify_one();
                }
                if waiter.writes {
                    break;
                }
            }
        }

        /// The threads in line, without those that only the parent of a forked
        /// child has.
        fn waiters(&self) -> MutexGuard<'_, VecDeque<Waiter>> {
            let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
            let process = Process::current();
            waiters.retain(|waiter| waiter.process == process);
            self.length.store(waiters.len(), Ordering::Relaxed);
            waiters
        }
    }

    /// What an attempt took, poisoned or not, or none where it took nothing.
    fn now<G>(attempt: TryLockResult<G>) -> Option<LockResult<G>> {
        match attempt {
            Ok(guard) => Some(Ok(guard)),
            Err(TryLockError::Poisoned(poison)) => Some(Err(poison)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Wakes the line of a lock once it is dropped.
    struct Wake<'a>(&'a Line);

    impl Drop for Wake<'_> {
        fn drop(&mut self) {
            self.0.wake();
        }
    }

    /// The guard of a reader. Its fields drop in their order, so the lock is let
    /// go before the line wakes.
    pub struct RwLockReadGuard<'a, T> {
        inner: std::sync::RwLockReadGuard<'a, T>,
        _wake: Wake<'a>,
    }

    /// The guard of a writer. Its fields drop in the order of
    /// [`RwLockReadGuard`].
    pub struct RwLockWriteGuard<'a, T> {
        inner: std::sync::RwLockWriteGuard<'a, T>,
        _wake: Wake<'a>,
    }

    impl<T> Deref for RwLockReadGuard<'_, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &T {
            &self.inner
        }
    }

    impl<T> Deref for RwLockWriteGuard<'_, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &T {
            &self.inner
        }
    }

    impl<T> DerefMut for RwLockWriteGuard<'_, T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut T {
            &mut self.inner
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc::channel;
        use std::sync::Barrier;
        use std::time::{Duration, Instant};

        /// Run `work` on a thread of its own, and hold it to its end within a
        /// limit that only a wait for good reaches.
        fn ends(work: impl FnOnce() + Send + 'static) {
            let (say, said) = channel();
            let thread = std::thread::spawn(move || {
                work();
                let _ = say.send(());
            });
            let ended = said.recv_timeout(Duration::from_secs(60));
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = ended {
                panic!("a thread waits for good");
            }
            thread.join().unwrap();
        }

        fn until(reached: impl Fn() -> bool) {
            while !reached() {
                std::thread::yield_now();
            }
        }

        impl<T> RwLock<T> {
            fn in_line(&self) -> usize {
                self.line.length.load(Ordering::SeqCst)
            }
        }

        /// A lock that no other thread holds is taken and let go beside its
        /// line, which this thread has locked all the time.
        #[test]
        fn a_free_lock_is_taken_and_let_go_without_the_line() {
            ends(|| {
                let lock = RwLock::new(1);
                let _line = lock.line.waiters.lock().unwrap();
                *lock.write().unwrap() += 1;
                *lock.try_write().unwrap() += 1;
                let (first, second) = (lock.read().unwrap(), lock.try_read().unwrap());
                assert_eq!((*first, *second), (3, 3));
            });
        }

        /// Many threads read and write at one time. A writer has the lock alone,
        /// readers have it with readers alone, no write is lost, and each thread
        /// comes to its end.
        #[test]
        fn many_threads_read_and_write_and_a_writer_is_alone() {
            const THREADS: usize = 12;
            const ROUNDS: usize = 3000;
            ends(|| {
                let lock = RwLock::new((0, 0));
                let (readers, writers) = (AtomicUsize::new(0), AtomicUsize::new(0));
                std::thread::scope(|scope| {
                    for thread in 0..THREADS {
                        let (lock, readers, writers) = (&lock, &readers, &writers);
                        scope.spawn(move || {
                            for round in 0..ROUNDS {
                                if (thread + round) % 3 == 0 {
                                    let mut value = lock.write().unwrap();
                                    assert_eq!(writers.fetch_add(1, Ordering::SeqCst), 0);
                                    assert_eq!(readers.load(Ordering::SeqCst), 0);
                                    value.0 += 1;
                                    if round % 16 == 0 {
                                        std::thread::yield_now();
                                    }
                                    value.1 += 1;
                                    writers.fetch_sub(1, Ordering::SeqCst);
                                } else {
                                    let value = lock.read().unwrap();
                                    readers.fetch_add(1, Ordering::SeqCst);
                                    assert_eq!(writers.load(Ordering::SeqCst), 0);
                                    assert_eq!(value.0, value.1);
                                    if round % 16 == 0 {
                                        std::thread::yield_now();
                                    }
                                    readers.fetch_sub(1, Ordering::SeqCst);
                                }
                            }
                        });
                    }
                });
                assert_eq!(
                    *lock.read().unwrap(),
                    (THREADS * ROUNDS / 3, THREADS * ROUNDS / 3)
                );
                assert_eq!(lock.in_line(), 0);
            });
        }

        /// Two threads take the lock in turn many times, and each comes to its
        /// end.
        #[test]
        fn each_release_reaches_the_one_thread_that_waits() {
            ends(|| {
                let turns = Arc::new(RwLock::new(0_usize));
                let threads: Vec<_> = (0..2)
                    .map(|own| {
                        let turns = Arc::clone(&turns);
                        std::thread::spawn(move || {
                            for _ in 0..20_000 {
                                let mut turn = turns.write().unwrap();
                                *turn += own;
                                drop(turn);
                                let _ = *turns.read().unwrap();
                            }
                        })
                    })
                    .collect();
                for thread in threads {
                    thread.join().unwrap();
                }
                assert_eq!(*turns.read().unwrap(), 20_000);
            });
        }

        /// Readers hold the lock until another reader has come in, or for a
        /// moment where none can. A writer goes in all the same.
        #[test]
        fn a_writer_goes_in_beside_readers_that_keep_coming() {
            ends(|| {
                let (lock, entered) = (RwLock::new(false), AtomicUsize::new(0));
                std::thread::scope(|scope| {
                    for _ in 0..4 {
                        scope.spawn(|| loop {
                            let written = lock.read().unwrap();
                            if *written {
                                break;
                            }
                            let own = entered.fetch_add(1, Ordering::SeqCst) + 1;
                            let since = Instant::now();
                            until(|| {
                                entered.load(Ordering::SeqCst) > own
                                    || since.elapsed() > Duration::from_millis(20)
                            });
                        });
                    }
                    until(|| entered.load(Ordering::SeqCst) > 20);
                    *lock.write().unwrap() = true;
                });
            });
        }

        /// Writers hold the lock until another writer asks for it. A reader goes
        /// in all the same.
        #[test]
        fn a_reader_goes_in_beside_writers_that_keep_coming() {
            ends(|| {
                let (lock, asked) = (RwLock::new(0_usize), AtomicUsize::new(0));
                let read = AtomicBool::new(false);
                std::thread::scope(|scope| {
                    for _ in 0..3 {
                        scope.spawn(|| {
                            while !read.load(Ordering::SeqCst) {
                                asked.fetch_add(1, Ordering::SeqCst);
                                let mut written = lock.write().unwrap();
                                asked.fetch_sub(1, Ordering::SeqCst);
                                *written += 1;
                                until(|| {
                                    asked.load(Ordering::SeqCst) > 0 || read.load(Ordering::SeqCst)
                                });
                            }
                        });
                    }
                    until(|| asked.load(Ordering::SeqCst) == 2 && lock.in_line() == 2);
                    assert!(*lock.read().unwrap() > 0);
                    read.store(true, Ordering::SeqCst);
                });
            });
        }

        /// Three readers and a writer wait in line, in this order. The readers
        /// go in together, and the writer after them.
        #[test]
        fn the_readers_ahead_of_a_writer_go_in_together() {
            ends(|| {
                let (lock, together) = (RwLock::new(0), Barrier::new(3));
                std::thread::scope(|scope| {
                    let held = lock.write().unwrap();
                    for reader in 0..3 {
                        let (lock, together) = (&lock, &together);
                        scope.spawn(move || {
                            let value = lock.read().unwrap();
                            together.wait();
                            assert_eq!(*value, 0);
                        });
                        until(|| lock.in_line() == reader + 1);
                    }
                    scope.spawn(|| *lock.write().unwrap() = 1);
                    until(|| lock.in_line() == 4);
                    drop(held);
                });
                assert_eq!(*lock.read().unwrap(), 1);
            });
        }

        /// A reader stands in line before a writer does. The writer leaves a free
        /// lock to it, and goes in once the reader has left the line.
        #[test]
        fn a_writer_goes_in_after_a_reader_ahead_of_it() {
            ends(|| {
                let lock = RwLock::new(0);
                let ahead = Waiter {
                    process: Process::current(),
                    writes: false,
                    turn: Arc::new(Condvar::new()),
                };
                lock.line.waiters.lock().unwrap().push_back(ahead);
                lock.line.length.store(1, Ordering::SeqCst);
                std::thread::scope(|scope| {
                    scope.spawn(|| *lock.write().unwrap() = 1);
                    until(|| lock.in_line() == 2);
                    // The writer waits once it has let the line go.
                    let mut waiters = lock.line.waiters.lock().unwrap();
                    assert_eq!(*lock.inner.try_read().unwrap(), 0);
                    assert_eq!(waiters.len(), 2);
                    waiters.pop_front();
                    drop(waiters);
                    lock.line.wake();
                });
                assert_eq!(*lock.read().unwrap(), 1);
            });
        }

        /// A try gives nothing where another guard is in its way, and where a
        /// thread stands in line. A later reader waits behind a writer in line.
        #[test]
        fn a_try_gives_nothing_where_the_lock_is_held_or_waited_for() {
            ends(|| {
                let lock = RwLock::new(0);
                std::thread::scope(|scope| {
                    let held = lock.read().unwrap();
                    assert!(lock.try_read().is_ok(), "readers share the lock");
                    assert!(matches!(lock.try_write(), Err(TryLockError::WouldBlock)));
                    scope.spawn(|| *lock.write().unwrap() = 1);
                    until(|| lock.in_line() == 1);
                    assert!(matches!(lock.try_read(), Err(TryLockError::WouldBlock)));
                    let reader = scope.spawn(|| *lock.read().unwrap());
                    until(|| lock.in_line() == 2);
                    drop(held);
                    assert_eq!(reader.join().unwrap(), 1);
                });
                let _held = lock.write().unwrap();
                assert!(matches!(lock.try_read(), Err(TryLockError::WouldBlock)));
                assert!(matches!(lock.try_write(), Err(TryLockError::WouldBlock)));
            });
        }

        /// A panic of a writer poisons the lock. Each thread in line still takes
        /// it, as poisoned, and so does each later call.
        #[test]
        fn a_poisoned_lock_goes_to_each_thread_in_line() {
            ends(|| {
                let lock = Arc::new(RwLock::new(7));
                let threads: Vec<_> = [true, false, true]
                    .into_iter()
                    .map(|writes| {
                        let lock = Arc::clone(&lock);
                        move || {
                            if writes {
                                *lock.write().err().unwrap().into_inner()
                            } else {
                                *lock.read().err().unwrap().into_inner()
                            }
                        }
                    })
                    .collect();
                let held = Arc::clone(&lock);
                let waiting = std::thread::spawn(move || {
                    let _held = held.write().unwrap();
                    until(|| held.in_line() == 3);
                    panic!("a panic of the writer");
                });
                until(|| lock.try_read().is_err());
                let threads: Vec<_> = threads.into_iter().map(std::thread::spawn).collect();
                assert!(waiting.join().is_err());
                for thread in threads {
                    assert_eq!(thread.join().unwrap(), 7);
                }
                assert!(matches!(lock.try_read(), Err(TryLockError::Poisoned(_))));
                assert!(matches!(lock.try_write(), Err(TryLockError::Poisoned(_))));
            });
        }

        /// A forked child has a copy of the line, with threads that only its
        /// parent has. Its own threads pass them.
        #[test]
        fn the_threads_of_another_process_in_line_are_passed() {
            ends(|| {
                let lock = RwLock::new(0);
                for writes in [true, false] {
                    lock.line.waiters.lock().unwrap().push_back(Waiter {
                        process: Process::current().another_with_the_same_id(),
                        writes,
                        turn: Arc::new(Condvar::new()),
                    });
                }
                lock.line.length.store(2, Ordering::SeqCst);
                assert_eq!(*lock.read().unwrap(), 0);
                assert_eq!(lock.in_line(), 0);
                *lock.write().unwrap() = 1;
                assert_eq!(*lock.read().unwrap(), 1);
            });
        }
    }
}
