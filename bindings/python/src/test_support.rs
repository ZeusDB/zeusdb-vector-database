//! What a test that stops a thread at a pause reaches the engine through,
//! being the checks of the interpreter rule and of a write made while a
//! search is held. Compiled under this crate's `test-support` feature alone,
//! so the wheel and every other build have none of it.
//!
//! `_Pause` is a private class of `_engine`. A test arms a thread on one,
//! either at the start of the released part of the thread's next call or at
//! a named point inside a mutation, and the thread waits there until another
//! thread releases it or the pause's limit passes; see
//! `zeusdb_vector_core::Pause`. Every method of a Python class runs with the
//! interpreter held, so a release that finds the armed thread waiting shows
//! that the call it paused did not hold the interpreter at the pause.
//!
//! `_record_beside_release` and `_record_in_attach` each make a log record,
//! the first on a thread that released the interpreter without
//! `interpreter::release`, and the second on one that took it back with
//! `interpreter::attach` in a released part. `_span_with_a_pause` makes a span
//! whose field pauses the thread that reads it. `_end_a_thread` has a thread
//! log and end, and holds it where its end asks for memory.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zeusdb_vector_core::{
    pause_arm, pause_call, pause_disarm, PanicPoint, Pause, PauseAt, PauseState,
};

use crate::interpreter::{attach, release};

/// Pause here where this thread is armed for its next call, under the
/// call's name. `run_released!` reaches it at the start of every released
/// part of a call made through `HNSWIndex::released` or the wait of
/// `HNSWIndex::cheap`, `detach_paused!` at the start of the released part of
/// a search and of a creation, and the drop of an `HNSWIndex` at its start.
pub(crate) fn pause_here(call: &'static str) {
    pause_call(call);
}

/// Make a record at `error` with the interpreter released through
/// `Python::detach` itself, so with no mark on this thread.
#[pyfunction(name = "_record_beside_release")]
#[allow(clippy::disallowed_methods)]
pub fn record_beside_release(py: Python<'_>) {
    py.detach(|| tracing::error!("A record beside the release"));
}

/// Make a record at `error` inside `interpreter::attach`, on a thread that
/// `interpreter::release` has marked.
#[pyfunction(name = "_record_in_attach")]
pub fn record_in_attach(py: Python<'_>) {
    release(py, || attach(|_| tracing::error!("A record in an attach")));
}

/// A field of a span, which pauses the thread that reads it.
struct PausedField;

impl std::fmt::Debug for PausedField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        pause_here("a field of a span");
        f.write_str("paused")
    }
}

/// Make the span `with_a_pause` with the interpreter released. Its field `value`
/// pauses the thread where the log filter reads it, as the span is made, or
/// after that where `later` is true.
#[pyfunction(name = "_span_with_a_pause")]
pub fn span_with_a_pause(py: Python<'_>, later: bool) {
    release(py, || {
        if later {
            tracing::error_span!("with_a_pause", value = tracing::field::Empty)
                .record("value", tracing::field::debug(PausedField));
        } else {
            drop(tracing::error_span!("with_a_pause", value = ?PausedField));
        }
    });
}

thread_local! {
    /// Whether this thread waits where it asks for memory next.
    static IS_ENDING: Cell<bool> = const { Cell::new(false) };
}

/// How far the thread of `end_a_thread` is.
static THREAD: AtomicU8 = AtomicU8::new(ENDED);
const RUNS: u8 = 0;
const WAITS: u8 = 1;
const GOES_ON: u8 = 2;
const ENDED: u8 = 3;

/// The allocator of an extension with this module.
#[cfg(not(test))]
mod allocator {
    use super::{Duration, Ordering, IS_ENDING, THREAD, WAITS};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::thread;
    use std::time::Instant;

    struct Allocator;

    #[global_allocator]
    static ALLOCATOR: Allocator = Allocator;

    // SAFETY: each method is that of `System`, which `alloc` can wait ahead of.
    unsafe impl GlobalAlloc for Allocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if IS_ENDING.try_with(|ending| ending.replace(false)) == Ok(true) {
                THREAD.store(WAITS, Ordering::SeqCst);
                let limit = Instant::now() + Duration::from_secs(60);
                while THREAD.load(Ordering::SeqCst) == WAITS && Instant::now() < limit {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
            System.dealloc(memory, layout);
        }
    }
}

/// Have a new thread make a record at `debug` in the span `search_batch`, and
/// end. Return when it has ended, or when its end asks for memory and waits
/// there, which is at most a minute and until `_let_it_end`.
#[pyfunction(name = "_end_a_thread")]
pub fn end_a_thread(py: Python<'_>) {
    release(py, || {
        THREAD.store(RUNS, Ordering::SeqCst);
        let ends = thread::spawn(|| {
            let span = tracing::debug_span!("search_batch");
            span.in_scope(|| tracing::debug!("The last record of a thread"));
            drop(span);
            IS_ENDING.set(true);
        });
        thread::spawn(move || {
            let _ = ends.join();
            THREAD.store(ENDED, Ordering::SeqCst);
        });
        while THREAD.load(Ordering::SeqCst) == RUNS {
            thread::sleep(Duration::from_millis(1));
        }
    });
}

/// Let the thread of `_end_a_thread` end, where it waits.
#[pyfunction(name = "_let_it_end")]
pub fn let_it_end() {
    let (waits, goes_on) = (Ordering::SeqCst, Ordering::SeqCst);
    let _ = THREAD.compare_exchange(WAITS, GOES_ON, waits, goes_on);
}

/// One pause, as a test arms, waits for and releases it.
#[pyclass(name = "_Pause", frozen)]
pub struct PyPause {
    pause: Arc<Pause>,
}

#[pymethods]
impl PyPause {
    /// A pause no thread has reached, which holds the thread that reaches it
    /// for `limit` seconds at most. `limit` is a number from 0 to 3600, and
    /// any other value raises `ValueError`. A limit of 0 records the call or
    /// the point that reached the pause and holds nothing.
    #[new]
    #[pyo3(signature = (limit = 30.0))]
    fn new(limit: f64) -> PyResult<Self> {
        let longest = Pause::LONGEST.as_secs_f64();
        if !(0.0..=longest).contains(&limit) {
            return Err(PyValueError::new_err(format!(
                "limit is a number of seconds from 0 to {longest}, got {limit}"
            )));
        }
        Ok(PyPause {
            pause: Arc::new(Pause::new(Duration::from_secs_f64(limit))),
        })
    }

    /// Arm the calling thread to pause here at the start of the released
    /// part of its next call, in place of any pause armed on it before.
    fn arm_next_call(&self) {
        pause_arm(PauseAt::NextCall, Arc::clone(&self.pause));
    }

    /// Arm the calling thread to pause here at the named point inside a
    /// mutation, in place of any pause armed on it before. A name that is
    /// no point's raises `ValueError` naming the points.
    fn arm_at(&self, point: &str) -> PyResult<()> {
        let Some(named) = PanicPoint::named(point) else {
            let points: Vec<&str> = PanicPoint::ALL.iter().map(|p| p.name()).collect();
            return Err(PyValueError::new_err(format!(
                "no point is named '{point}'. The points are {}",
                points.join(", ")
            )));
        };
        pause_arm(PauseAt::Point(named), Arc::clone(&self.pause));
        Ok(())
    }

    /// Pause nowhere on the calling thread.
    #[staticmethod]
    fn disarm() {
        pause_disarm();
    }

    /// Wait with the interpreter released until a thread reaches the pause
    /// or its limit passes, and give the name of the call or the point that
    /// reached it, or `None` where no thread has.
    fn wait_reached(&self, py: Python<'_>) -> Option<&'static str> {
        let pause = &self.pause;
        release(py, || pause.wait_reached(pause.limit())).reached()
    }

    /// Let the thread waiting at the pause go, and say whether a thread was
    /// waiting. A release that finds no thread waiting changes nothing.
    fn release(&self) -> bool {
        self.pause.release()
    }

    /// The name of the call or the point that reached the pause, or `None`.
    #[getter]
    fn reached(&self) -> Option<&'static str> {
        self.pause.state().reached()
    }

    /// `"armed"` before any thread reaches the pause, `"waiting"` while one
    /// waits at it, `"released"` once a release let it go, and
    /// `"timed_out"` once the limit let it go.
    #[getter]
    fn state(&self) -> &'static str {
        match self.pause.state() {
            PauseState::Armed => "armed",
            PauseState::Waiting(_) => "waiting",
            PauseState::Released(_) => "released",
            PauseState::TimedOut(_) => "timed_out",
        }
    }
}
