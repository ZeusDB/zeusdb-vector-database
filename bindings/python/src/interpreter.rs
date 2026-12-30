//! Where the binding releases the interpreter and takes it back.
//!
//! [`release`] is the one place that calls `Python::detach`, and [`attach`] the
//! one place that calls `Python::attach`. Each marks its thread. [`wait`] reads
//! the mark, for code that a thread can reach with the interpreter and without
//! it, such as the writer of a log record.

use pyo3::{ffi, Python};
use std::cell::Cell;

thread_local! {
    /// Whether this thread is inside [`release`], and not inside an [`attach`]
    /// that the released part made.
    static RELEASED: Cell<bool> = const { Cell::new(false) };
}

/// Holds the mark at a value, and gives it back the one it had.
struct Mark(bool);

impl Mark {
    fn set(released: bool) -> Self {
        Mark(RELEASED.replace(released))
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        RELEASED.set(self.0);
    }
}

/// Run `work` with the interpreter released. `clippy.toml` disallows
/// `Python::detach` everywhere else.
#[allow(clippy::disallowed_methods)]
pub(crate) fn release<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        let _mark = Mark::set(true);
        work()
    })
}

/// Run `work` with the interpreter held, which can wait for it. `clippy.toml`
/// disallows `Python::attach` everywhere else.
#[allow(clippy::disallowed_methods)]
pub(crate) fn attach<T>(work: impl for<'py> FnOnce(Python<'py>) -> T) -> T {
    let _mark = Mark::set(false);
    Python::attach(work)
}

/// Run `work`, which can wait for another thread, with the interpreter
/// released, whether or not this thread holds it.
pub(crate) fn wait<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    if holds_interpreter() {
        // SAFETY: this thread holds the interpreter.
        release(unsafe { Python::assume_attached() }, work)
    } else {
        work()
    }
}

/// Whether this thread holds the interpreter. Python ends the process where a
/// thread that does not hold it releases it.
///
/// Python has a state for each thread that runs Python code. It has none for a
/// thread of the engine's own, and none for any thread once the interpreter is
/// gone. A thread with a state and without the mark holds the interpreter,
/// unless it released it without [`release`]. `PyGILState_Ensure` tells the
/// two apart. It gives `PyGILState_LOCKED` where the thread held the
/// interpreter, and has waited for nothing then. It gives
/// `PyGILState_UNLOCKED` where the thread did not, and has taken it, up to
/// `PyGILState_Release`.
fn holds_interpreter() -> bool {
    // SAFETY: any thread can ask for its own state at any time.
    let state = unsafe { ffi::PyGILState_GetThisThreadState() };
    if state.is_null() || RELEASED.get() {
        return false;
    }
    // SAFETY: the interpreter is there, since this thread has a state in it,
    // and the second call ends the first on the same thread.
    unsafe {
        let before = ffi::PyGILState_Ensure();
        ffi::PyGILState_Release(before);
        before == ffi::PyGILState_STATE::PyGILState_LOCKED
    }
}
