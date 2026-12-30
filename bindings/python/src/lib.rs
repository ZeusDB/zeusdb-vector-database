// lib.rs
//
// The binding, which is what touches Python: the classes, the argument
// parsing, the result construction, the logging control, and the conversion
// below of an engine failure into an exception. The index itself is
// zeusdb-vector-hnsw, over the engine's floor in zeusdb-vector-core, and
// every method here parses, calls one operation on the collection through the
// rule a panic keeps, and converts what comes back, releasing the interpreter
// lock around any call that may wait for an engine guard.

// A narrowing cast in this crate's library code states its bound in an
// `#[expect]` beside it, so a cast with no stated bound fails the lint gate,
// and an `#[expect]` whose cast is gone fails it too. Test code is left out.
#![cfg_attr(not(test), warn(clippy::cast_possible_truncation))]

/// The part of a call that runs with the interpreter released: `$body`
/// inside `Collection::run` on `$inner` as `$operation`, through
/// `interpreter::release`, with the result converted for the method that
/// returns it.
///
/// Under the `test-support` feature the released part starts at the pause a
/// test of the interpreter rule arms for its next call; see `test_support`.
/// Without the feature the expansion is the release alone.
///
/// It is a macro defined here, ahead of `hnsw_index`, so that each of its
/// two uses there is one line and adds no line to that module. Every log
/// record carries its file and line, so a line added above a tracing call
/// site changes what the log prints and what the wheel holds.
macro_rules! run_released {
    ($py:expr, $inner:expr, $operation:expr, $body:expr) => {
        Ok(crate::interpreter::release($py, || {
            #[cfg(feature = "test-support")]
            crate::test_support::pause_here($operation);
            $inner.run($operation, || $body)
        })?)
    };
}

/// `interpreter::release` of a closure with its return type written out, for a
/// call that releases the interpreter for its work by itself, being `search()`
/// and `create()`.
///
/// Under the `test-support` feature the closure's body starts at the pause a
/// test arms for its next call, under `$operation`; see `test_support`.
/// Without the feature the expansion is the call of `interpreter::release` on
/// the closure as written, token for token.
///
/// It is a macro defined here for the reason `run_released!` is one: its use
/// in `hnsw_index` replaces one line and adds none.
#[cfg(feature = "test-support")]
macro_rules! detach_paused {
    ($py:expr, $operation:expr, || -> $ret:ty { $($body:tt)* }) => {
        crate::interpreter::release($py, || -> $ret {
            crate::test_support::pause_here($operation);
            $($body)*
        })
    };
}
#[cfg(not(feature = "test-support"))]
macro_rules! detach_paused {
    ($py:expr, $operation:expr, || -> $ret:ty { $($body:tt)* }) => {
        crate::interpreter::release($py, || -> $ret { $($body)* })
    };
}

mod conversion;
mod durability;
mod first_use;
mod hnsw_index;
mod interpreter;
mod log_file;
mod log_filter;
mod log_spans;
mod logging;
mod names;
#[cfg(feature = "test-support")]
mod test_support;
mod thread_state;
mod tokenizer;

use pyo3::prelude::*;
use zeusdb_vector_core::{Error, Exception};
use zeusdb_vector_hnsw::{run_without_index, Collection, JournalPolicy};

/// An engine failure on its way to Python.
///
/// Every engine module raises [`Error`], whose `exception` names the class as
/// a value. `Error` and `PyErr` are both foreign to this crate, so the orphan
/// rule refuses `impl From<Error> for PyErr` here, and this newtype is the
/// local type the conversion hangs on. It holds the `PyErr` already built,
/// so a `?` on a PyO3 result lands in it as well, through the second `From`
/// below, and a function this crate exposes to PyO3 returns
/// `Result<T, PyEngineError>` wherever its body raises an engine failure.
/// PyO3 accepts any error type that converts into a `PyErr` from a
/// `#[pymethods]` or `#[pyfunction]` body, which the `From` into `PyErr` is.
/// Nothing else in the crate builds a `PyErr` from an engine failure.
pub struct PyEngineError(PyErr);

impl From<Error> for PyEngineError {
    fn from(error: Error) -> Self {
        // A failure inside a tokenizer the caller wrote is the caller's own
        // exception, carried out through the engine, and it is raised as
        // itself so the caller reads their own class and traceback.
        if let Error::TokenizerFailed(inner) = error {
            return match inner.downcast::<PyErr>() {
                Ok(raised) => PyEngineError(*raised),
                Err(other) => PyEngineError(pyo3::exceptions::PyRuntimeError::new_err(
                    Error::TokenizerFailed(other).to_string(),
                )),
            };
        }
        let message = error.to_string();
        PyEngineError(match error.exception() {
            Exception::Value => pyo3::exceptions::PyValueError::new_err(message),
            Exception::Runtime => pyo3::exceptions::PyRuntimeError::new_err(message),
            Exception::Key => pyo3::exceptions::PyKeyError::new_err(message),
            Exception::FileNotFound => pyo3::exceptions::PyFileNotFoundError::new_err(message),
        })
    }
}

impl From<PyErr> for PyEngineError {
    fn from(err: PyErr) -> Self {
        PyEngineError(err)
    }
}

/// The one numpy failure the parsers raise through `?`, being a slice taken
/// of an array that is not contiguous.
impl From<numpy::AsSliceError> for PyEngineError {
    fn from(err: numpy::AsSliceError) -> Self {
        PyEngineError(err.into())
    }
}

/// What `#[instrument(err)]` records when a method returns an error. It is
/// the `PyErr`'s own rendering, `<class>: <message>`.
impl std::fmt::Display for PyEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl From<PyEngineError> for PyErr {
    fn from(err: PyEngineError) -> PyErr {
        err.0
    }
}

/// Open a saved index, for ``VectorDatabase.load()``.
// The load runs with the interpreter lock released, so nothing in it may
// touch Python. It keeps the tokenizer of the caller, and never calls it.
#[pyfunction]
#[pyo3(name = "_load_index", signature = (path, tokenizer = None, durability = None, interval_ms = None, checkpoint_only = false, repair = false))]
fn load_index(
    py: Python<'_>,
    path: &str,
    tokenizer: Option<&Bound<PyAny>>,
    durability: Option<&str>,
    interval_ms: Option<i64>,
    checkpoint_only: bool,
    repair: bool,
) -> Result<hnsw_index::HNSWIndex, PyEngineError> {
    run_without_index("load()", || {
        load_index_body(
            py,
            path,
            tokenizer,
            durability,
            interval_ms,
            checkpoint_only,
            repair,
        )
    })
}

/// The body of `load_index`, run through the rule a panic keeps by it.
fn load_index_body(
    py: Python<'_>,
    path: &str,
    tokenizer: Option<&Bound<PyAny>>,
    durability: Option<&str>,
    interval_ms: Option<i64>,
    checkpoint_only: bool,
    repair: bool,
) -> Result<hnsw_index::HNSWIndex, PyEngineError> {
    let interval_ms = conversion::count_if_given(interval_ms, "interval_ms")?.map(|ms| ms as u64);
    let tokenizer = tokenizer
        .map(|argument| tokenizer::tokenizer_from_python(argument, "tokenizer"))
        .transpose()?;
    let named = durability.is_some() || interval_ms.is_some();
    let policy = if checkpoint_only {
        if repair {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "repair=True reads the journal to repair it, and checkpoint_only=True reads no \
                 journal, so the two do not go together",
            )
            .into());
        }
        if named {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "checkpoint_only=True opens the checkpoint alone and attaches no journal, so \
                 durability and interval_ms do not apply to it",
            )
            .into());
        }
        JournalPolicy::CheckpointOnly
    } else {
        let durability = durability::parse_durability(durability.unwrap_or("call"), interval_ms)?;
        if repair {
            JournalPolicy::Repair(durability)
        } else {
            JournalPolicy::Replay(durability)
        }
    };
    let (inner, recovery) =
        interpreter::release(py, || Collection::recover_with(path, tokenizer, policy))?;
    if named && !recovery.journaled {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "load names a durability and the directory at '{}' has no journal. A durability \
             applies to a journaled directory; index.journal_to(path) opens a journal beside \
             one that has none.",
            path
        ))
        .into());
    }
    let warning = recovery
        .repair_warning(path)
        .or_else(|| recovery.read_only_warning(path));
    let mut give = |message| {
        let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
        let message = std::ffi::CString::new(message)
            .unwrap_or_else(|_| c"The directory was loaded with a warning.".to_owned());
        // This function has no Python frame of its own, so the first level is
        // `VectorDatabase.load` and the second the line that called it.
        PyErr::warn(py, category.as_any(), &message, 2)
    };
    // Where the caller's filters raise this one, the file that the next one
    // may rest on stays for the next load.
    warning.into_iter().try_for_each(&mut give)?;
    let given = recovery
        .journal_warnings(path)
        .into_iter()
        .chain(recovery.replaced_warning(path))
        .try_for_each(&mut give);
    // After the warnings, one that the caller's filters raise included, since
    // it deletes the file that the first of them may rest on.
    let ended = interpreter::release(py, || inner.end_load());
    given?;
    ended?;
    Ok(hnsw_index::HNSWIndex::wrap_loaded(inner, recovery))
}

/// The extension module of ``zeusdb_vector_database``.
// The name `_engine` stands here and under `module-name` in
// `pyproject.toml`. The crate is named `zeusdb_vector_database`, which is
// the root of the target of each record that the engine logs.
#[pymodule(name = "_engine")]
fn engine(py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    // Core classes. Neither carries a `#[new]`, so both are importable for
    // isinstance checks and annotations while direct construction raises
    // TypeError. Indexes come from `_create_hnsw_index` or `_load_index`.
    m.add_class::<hnsw_index::HNSWIndex>()?;
    m.add_class::<hnsw_index::AddResult>()?;

    // Index construction, private because VectorDatabase.create is the
    // documented route and applies the defaults this function does not.
    m.add_function(wrap_pyfunction!(hnsw_index::create_hnsw_index, m)?)?;

    // The load function, private because VectorDatabase.load is the
    // documented route.
    m.add_function(wrap_pyfunction!(load_index, m)?)?;

    // Optional logging control for power users
    m.add_function(wrap_pyfunction!(logging::py_init_logging, m)?)?;
    m.add_function(wrap_pyfunction!(logging::py_init_file_logging, m)?)?;
    m.add_function(wrap_pyfunction!(logging::is_logging_initialized, m)?)?;

    // What logging_config.py calls: the setup of the engine's logging at the
    // import of the package, the close of its log file in shutdown_logging(),
    // and on Windows the handle of the Python layer's log file.
    m.add_function(wrap_pyfunction!(logging::start_logging, m)?)?;
    m.add_function(wrap_pyfunction!(log_file::close, m)?)?;
    #[cfg(windows)]
    m.add_function(wrap_pyfunction!(log_file::append_handle, m)?)?;
    m.add_function(wrap_pyfunction!(thread_state::is_scheduled_py, m)?)?;

    // Drain the engine's log file before the process exits.
    //
    // The `file` target writes from a thread fed by a queue, and a thread is
    // killed at process exit wherever it happens to be, so without this
    // whatever is still queued is never written. The Python layer's own handle
    // on the file stays open for the hooks that run after this one.
    //
    // `atexit` runs its callbacks last-in-first-out during interpreter
    // finalization, before any module is torn down. Registering at import time
    // therefore puts this behind every hook the application registers later,
    // which is what a drain wants. It does not run on `os._exit` or on an
    // abort, and nothing can run there.
    let close = m.getattr("_close_log_file")?;
    py.import("atexit")?.call_method1("register", (close,))?;

    // A child of `multiprocessing` can end with no hook run, so a call in it
    // waits until the log file has its record.
    log_file::find_parent(py);

    // Close this process's lock files in a child forked from it, and let the
    // child take the engine's log file over.
    //
    // A lock on an open file is shared by every copy of the file, and a child
    // forked from this process holds a copy of each lock file the process has
    // open, so a child that lives on would keep the directories locked after
    // this process lets them go or ends. The child closes its copies just
    // after the fork, which leaves every lock with this process. The lock
    // files are held across the fork, so no other thread opens one while the
    // process is copied. Another thread that forks can hold them, and needs
    // the interpreter to let them go, so the wait for them releases it.
    // `os.register_at_fork` exists on POSIX alone, and the hooks are not
    // attributes of the module.
    //
    // The process makes no value of its own at a first use while it is copied;
    // see `first_use`.
    let os = py.import("os")?;
    if os.hasattr("register_at_fork")? {
        first_use::at_import(m)?;
        let hooks = pyo3::types::PyDict::new(py);
        hooks.set_item(
            "before",
            pyo3::types::PyCFunction::new_closure(py, None, None, |args, _| -> PyResult<()> {
                interpreter::release(args.py(), zeusdb_vector_core::hold_lock_files_for_fork);
                first_use::before_fork(args.py())
            })?,
        )?;
        hooks.set_item(
            "after_in_parent",
            pyo3::types::PyCFunction::new_closure(py, None, None, |_, _| -> PyResult<()> {
                zeusdb_vector_core::release_lock_files_after_fork();
                Ok(())
            })?,
        )?;
        hooks.set_item(
            "after_in_child",
            pyo3::types::PyCFunction::new_closure(py, None, None, |_, _| -> PyResult<()> {
                zeusdb_vector_core::see_forked_child();
                zeusdb_vector_core::close_lock_files_in_forked_child();
                log_file::take_over();
                Ok(())
            })?,
        )?;
        os.call_method("register_at_fork", (), Some(&hooks))?;
    }

    // The pause a test of the interpreter rule arms, and the records a test
    // makes, registered after every other name and under the `test-support`
    // feature alone; see `test_support`.
    #[cfg(feature = "test-support")]
    {
        m.add_class::<test_support::PyPause>()?;
        m.add_function(wrap_pyfunction!(test_support::record_beside_release, m)?)?;
        m.add_function(wrap_pyfunction!(test_support::record_in_attach, m)?)?;
        m.add_function(wrap_pyfunction!(test_support::span_with_a_pause, m)?)?;
        m.add_function(wrap_pyfunction!(test_support::end_a_thread, m)?)?;
        m.add_function(wrap_pyfunction!(test_support::let_it_end, m)?)?;
    }

    Ok(())
}

// The test build's allocator, which holds every request to a ceiling and a
// fuzzer's reads to a bound. See `zeusdb_vector_core::test_support`.
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: zeusdb_vector_core::test_support::Bounded =
    zeusdb_vector_core::test_support::Bounded;
