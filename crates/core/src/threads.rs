//! The threads that the engine's parallel loops run on.
//!
//! A child process that `fork()` makes holds a copy of its parent's memory and
//! none of its parent's threads, and a loop handed to a pool with no threads
//! never returns. So a pool belongs to the process that started it. A process
//! that finds the pool of another one starts its own at its first loop, and
//! leaves the other as it is.
//!
//! Every `rayon` loop of the engine runs inside [`on_threads`], or on a pool
//! that its call builds and drops.

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::OnceLock;

use rayon::{ThreadPool, ThreadPoolBuilder};
use tracing::dispatcher::{get_default, Dispatch};
use tracing::span::Id;

use crate::process::Process;

/// A pool and the process that started its threads.
struct Started {
    process: Process,
    pool: ThreadPool,
}

/// The pool this process last saw, or null.
///
/// Nothing here takes a lock, which a child can find held for good. The pointer
/// is to a leaked box. A stored box is never freed, so a reference into it holds
/// until the process ends.
struct Pools(AtomicPtr<Started>);

static POOLS: Pools = Pools::new();

impl Pools {
    const fn new() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    /// The pool of `process`, which must be the calling process, started at
    /// the first call.
    ///
    /// # Panics
    ///
    /// Panics where the system starts no thread.
    fn of(&self, process: Process) -> &'static ThreadPool {
        let seen = self.0.load(Ordering::Acquire);
        // SAFETY: a pointer in `self.0` is null or comes from the
        // `Box::into_raw` below, and a stored box is never freed.
        if let Some(started) = unsafe { seen.as_ref() } {
            if started.process == process {
                return &started.pool;
            }
        }
        let pool = ThreadPoolBuilder::new()
            .build()
            .expect("the system starts the threads of the engine's pool");
        let made = Box::into_raw(Box::new(Started { process, pool }));
        match self
            .0
            .compare_exchange(seen, made, Ordering::AcqRel, Ordering::Acquire)
        {
            // SAFETY: `made` is stored, so it is never freed.
            Ok(_) => unsafe { &(*made).pool },
            Err(first) => {
                // SAFETY: `made` was not stored, so this thread alone holds it.
                drop(unsafe { Box::from_raw(made) });
                // SAFETY: a thread of this process stored `first` since the
                // load above, so it is not null and is never freed.
                unsafe { &(*first).pool }
            }
        }
    }
}

/// Run `work` with every `rayon` loop in it on this process's own threads, and
/// return what it returns.
pub fn on_threads<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    POOLS.of(Process::current()).install(work)
}

/// Finds the log span that a thread is inside of.
static SPAN_OF_THREAD: OnceLock<fn() -> Option<Id>> = OnceLock::new();

/// Have [`CallSpan::here`] find the span with `find`. The setup of the engine's
/// logging gives it once, and a later call changes nothing.
pub fn find_call_spans_with(find: fn() -> Option<Id>) {
    let _ = SPAN_OF_THREAD.set(find);
}

/// The log span of a call, for the threads that go on with the call.
pub struct CallSpan(Option<(Dispatch, Id)>);

/// A thread is inside a [`CallSpan`] for as long as this is there.
pub struct InCallSpan<'a>(&'a CallSpan);

impl CallSpan {
    /// The span that the calling thread is inside of, or none.
    pub fn here() -> Self {
        let id = SPAN_OF_THREAD.get().and_then(|find| find());
        Self(id.map(|id| {
            let log = get_default(Dispatch::clone);
            let id = log.clone_span(&id);
            (log, id)
        }))
    }

    /// Have the calling thread go into the span.
    pub fn enter(&self) -> InCallSpan<'_> {
        if let Some((log, id)) = &self.0 {
            log.enter(id);
        }
        InCallSpan(self)
    }
}

impl Drop for InCallSpan<'_> {
    fn drop(&mut self) {
        if let Some((log, id)) = &self.0 .0 {
            log.exit(id);
        }
    }
}

impl Drop for CallSpan {
    fn drop(&mut self) {
        if let Some((log, id)) = self.0.take() {
            log.try_close(id);
        }
    }
}

/// Make the collector that the threads of every pool of the process share,
/// which `rayon` makes the first time a thread of a pool looks for a job.
///
/// The calling thread runs a pool of one thread, up to the end of its one job.
/// So this starts no thread, and the calling thread is in no pool afterwards.
pub fn make_shared_values() {
    let mut only = None;
    let pool = ThreadPoolBuilder::new()
        .num_threads(1)
        .spawn_handler(|thread| {
            only = Some(thread);
            Ok(())
        })
        .build();
    if let (Ok(pool), Some(thread)) = (pool, only) {
        pool.spawn(|| {});
        // The pool ends once its job is done, and the thread's run with it.
        drop(pool);
        thread.run();
    }
}

/// How many threads [`on_threads`] runs a loop on.
pub fn thread_count() -> usize {
    POOLS.of(Process::current()).current_num_threads()
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use rayon::prelude::*;

    use super::*;

    /// A process keeps the pool it started, and a later one starts its own, which
    /// runs a loop, also where it has the ID of the first.
    #[test]
    fn a_process_keeps_one_pool_and_a_later_process_starts_its_own() {
        let pools = Pools::new();
        let process = Process::current();
        let first = pools.of(process);
        assert!(std::ptr::eq(first, pools.of(process)));
        let later = pools.of(process.another_with_the_same_id());
        assert!(!std::ptr::eq(first, later));
        assert!(std::ptr::eq(
            later,
            pools.of(process.another_with_the_same_id())
        ));
        assert_eq!(
            later.install(|| (0..1_000_u64).into_par_iter().sum::<u64>()),
            499_500
        );
    }

    /// Threads whose first loops start at one moment all get one pool.
    #[test]
    fn threads_that_start_together_share_one_pool() {
        let pools = Pools::new();
        let process = Process::current();
        let together = Barrier::new(4);
        let given: Vec<usize> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        together.wait();
                        std::ptr::from_ref(pools.of(process)) as usize
                    })
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(given.iter().all(|pool| *pool == given[0]), "{given:?}");
    }

    /// The thread that makes the shared values comes back, as often as it makes
    /// them, and is in no pool then.
    #[test]
    fn the_thread_that_makes_the_shared_values_is_in_no_pool_afterwards() {
        for _ in 0..3 {
            make_shared_values();
            assert_eq!(rayon::current_thread_index(), None);
        }
    }

    /// A loop inside `on_threads` runs on the threads that `thread_count`
    /// counts.
    #[test]
    fn a_loop_runs_on_the_threads_that_are_counted() {
        let inside = on_threads(rayon::current_num_threads);
        assert_eq!(inside, thread_count());
        assert!(on_threads(rayon::current_thread_index).is_some());
    }
}
