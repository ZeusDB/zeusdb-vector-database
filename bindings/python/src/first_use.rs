//! The values that PyO3, the numpy crate, `rayon` and the standard library make
//! at their first use and keep for the process, and on macOS the function that
//! gives the state of a thread.
//!
//! While a thread makes such a value, every other thread that reads it waits
//! for that thread. A child that `fork()` makes has none of its parent's other
//! threads. So the process makes no such value during a fork. [`at_import`]
//! makes every one that needs no NumPy, which the import does not load.
//! [`numpy`] makes the others, ahead of the first call that reads one, and
//! [`before_fork`] waits for them.

use crate::{conversion, interpreter, names};
use numpy::{PyArray1, PyArrayMethods, PyUntypedArray};
use pyo3::exceptions::PyException;
use pyo3::panic::PanicException;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PySequence};
use pyo3::PyTypeInfo;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether a call of this process reads the values that need NumPy.
static WANTED: AtomicBool = AtomicBool::new(false);

/// Whether they are made.
static MADE: AtomicBool = AtomicBool::new(false);

/// Make every value that needs no NumPy, once `module` holds its functions.
pub(crate) fn at_import(module: &Bound<PyModule>) -> PyResult<()> {
    let py = module.py();
    names::make(py);
    zeusdb_vector_core::make_shared_values();
    #[cfg(target_os = "macos")]
    crate::thread_state::find_function();
    let _ = std::io::stdout();
    // The mark that PyO3 sets where a thread takes the interpreter.
    interpreter::release(py, || interpreter::attach(|_| ()));
    PanicException::type_object(py);
    PySequence::type_object(py);
    // The names PyO3 reads a type by.
    let int = py.get_type::<PyInt>();
    int.name()?;
    int.module()?;
    int.qualname()?;
    int.fully_qualified_name()?;
    // The name PyO3 reads a NumPy `bool` by. It tells one by the names of the
    // type.
    py.eval(
        c"type('bool', (), {'__module__': 'numpy', '__bool__': lambda self: True})()",
        None,
        None,
    )?
    .extract::<bool>()?;
    // The names PyO3 notes the argument on a `TypeError` by, and prints a
    // traceback by.
    if let Err(refused) = py.eval(c"_load_index(0)", None, Some(&module.dict())) {
        if let Some(traceback) = refused.traceback(py) {
            traceback.format()?;
        }
    }
    Ok(())
}

/// Make the values that need NumPy, ahead of a call that reads one.
///
/// A fork under way can have found them not wanted, so this waits for its end.
/// This sets `WANTED` with the interpreter held, and [`before_fork`] reads it
/// so, once the fork holds the process's lock files.
pub(crate) fn numpy(py: Python<'_>) -> PyResult<()> {
    if MADE.load(Ordering::Acquire) {
        return Ok(());
    }
    WANTED.store(true, Ordering::Release);
    interpreter::release(py, zeusdb_vector_core::wait_for_fork);
    make_with_numpy(py)
}

/// Wait until the values that need NumPy are made, where a call reads them.
/// The caller holds the process's lock files for the fork.
pub(crate) fn before_fork(py: Python<'_>) -> PyResult<()> {
    if WANTED.load(Ordering::Acquire) && !MADE.load(Ordering::Acquire) {
        make_with_numpy(py)?;
    }
    Ok(())
}

/// Make the values that need NumPy, or wait for the thread that makes them,
/// with the interpreter released. Where NumPy does not load, the call that
/// reads a value says so.
fn make_with_numpy(py: Python<'_>) -> PyResult<()> {
    if let Err(error) = py.import(names::numpy(py)) {
        return if error.is_instance_of::<PyException>(py) {
            Ok(())
        } else {
            Err(error)
        };
    }
    PyUntypedArray::type_object(py);
    numpy::npyffi::is_numpy_2(py);
    // The table of the arrays that extension modules borrow.
    drop(PyArray1::<f32>::zeros(py, 0, false).try_readonly());
    conversion::numpy_complex(py)?;
    MADE.store(true, Ordering::Release);
    Ok(())
}
