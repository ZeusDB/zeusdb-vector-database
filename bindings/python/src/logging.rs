//! # ZeusDB Vector Database - Rust Logging Module
//!
//! This module provides structured logging for the Rust backend, set up by the
//! Python layer when the package is imported, with optional programmatic
//! overrides.
//!
//! ## Important Notes
//!
//! - **Global and immutable**: After any initialization (auto or manual), the logging
//!   configuration is process-global and cannot be changed. Subsequent `init_*` calls
//!   will return `False` and have no effect, or raise `ValueError` for an empty
//!   `log_dir` or, where `RUST_LOG` is unset or does not parse, for a level they
//!   cannot read.
//! - **File target**: `ZEUSDB_LOG_FILE` names the file that is written, as given
//!   (e.g. `app.log` writes `app.log`). A path that names a folder, such as `.` or
//!   `logs/`, writes no file, and the target falls back to stderr as for a file it
//!   cannot open. Set `ZEUSDB_LOG_ROTATION=daily` to start a new file each
//!   day, which appends a date (`app.log.2026-08-03`). The resolved path is
//!   logged at startup, at `info` where the file opens and at `warn` where it
//!   cannot. Rotation is also available through
//!   `init_file_logging(log_dir, level, file_prefix)`, whose `file_prefix` is a
//!   prefix by name and by behaviour.
//! - **Programmatic control**: To take control programmatically, set
//!   `ZEUSDB_DISABLE_AUTO_LOGGING=1` before import, then call Python `init_*` functions.
//! - **A full queue**: the `file` target writes from a thread fed by a queue. A
//!   record that finds the queue full waits for a place. Where the file takes
//!   nothing for one second, such a record is dropped, and so is each later one,
//!   until the file takes a record.
//! - **Drained at exit**: importing the module registers a drain of the queue
//!   with `atexit`.
//!   `os._exit` and an abort run no hook, and records still queued at either are
//!   lost. The drain gives up on a file that takes nothing for one second.
//!   `stdout` and `stderr` have no queue.
//! - **A child process**: a call in a child made with `fork()` or by
//!   `multiprocessing` waits until the file has its record, or takes nothing
//!   for one second; see `log_file`. A forked child takes no lock for a record
//!   on `stdout` or `stderr`; see `Stream`.
//!
//! ## Environment Variables
//!
//! `logging_config.py` reads the `ZEUSDB_` variables and hands their settings
//! to `start_logging`. This module reads the other two itself.
//!
//! - `RUST_LOG`: Controls log filtering (takes precedence over ZEUSDB_LOG_LEVEL); format/target still come from ZEUSDB_*. An empty value counts as unset
//! - `ZEUSDB_LOG_LEVEL`: trace, debug, info, warn, error (default: by environment)
//! - `ZEUSDB_LOG_FORMAT`: human, json (default: by environment)
//! - `ZEUSDB_LOG_TARGET`: stdout, stderr, file (default: file where ZEUSDB_LOG_FILE is set, stderr otherwise)
//! - `ZEUSDB_LOG_FILE`: log file path, written as given, and a path that names a folder writes no file (default, where unset or empty: zeusdb.log)
//! - `ZEUSDB_LOG_ROTATION`: daily, never (default: never). daily appends a date to the file name
//! - `ZEUSDB_DISABLE_AUTO_LOGGING`: true, 1 or yes to disable auto-init (for programmatic control)
//! - `ZEUSDB_DISABLE_AUTOLOG`: deprecated alias for the above, honoured for compatibility
//! - `NO_COLOR`: Disable colored output (respects standard)
//!
//! ## Usage Examples
//!
//! ```rust
//! use tracing::{info, debug, warn, error, trace};
//!
//! // Simple structured logging
//! info!("Index created successfully");
//!
//! // Structured logging with fields
//! info!(
//!     operation = "vector_add",
//!     vector_count = 1000,
//!     duration_ms = 150,
//!     "Batch operation completed"
//! );
//! ```
//!
//! ## Configuration Examples
//!
//! ```bash
//! # JSON to console (matches Python init defaults)
//! export ZEUSDB_LOG_FORMAT=json
//! export ZEUSDB_LOG_TARGET=stdout
//!
//! # Human-readable to a named file
//! export ZEUSDB_LOG_FORMAT=human
//! export ZEUSDB_LOG_TARGET=file
//! export ZEUSDB_LOG_FILE=logs/zeusdb.log  # Writes logs/zeusdb.log
//!
//! # The same, rotated to a new file each day
//! export ZEUSDB_LOG_ROTATION=daily        # Writes logs/zeusdb.log.2026-08-03
//! ```

use pyo3::prelude::*;
use std::ffi::OsStr;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Once;
use tracing_appender::rolling::Rotation;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use zeusdb_vector_core::Error;

use crate::interpreter;
use crate::log_file::{self, Place};
use crate::log_filter::Filter;
use crate::log_spans::{self, Form, Spans};
use crate::PyEngineError;

static INIT: Once = Once::new();

/// Run `start` as the one setup of the engine's logging, unless one has run
///
/// The interpreter is held to its end, so no other thread forks the process
/// inside it. A record can wait for its stream, so `start` writes none.
fn set_up_once(start: impl FnOnce()) {
    INIT.call_once(start);
}

/// Have the records that `filter` takes written to `writer`, each as `form` says
fn install<W>(filter: Filter, form: Form, writer: W)
where
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    zeusdb_vector_core::find_call_spans_with(log_spans::current);
    let layer = log_spans::layer(form, writer);
    let _ = Spans.with(filter).with(layer).try_init();
}

/// A standard stream, as the log layer writes its records there
enum Stream {
    Stdout,
    Stderr,
}

impl Stream {
    /// Write `record` whole
    ///
    /// A forked child writes to the descriptor of the stream by its number.
    /// There, a thread that only the parent has can hold the lock of the
    /// standard library on the stream, or can be inside its one setup of it.
    fn put(&self, record: &[u8]) -> io::Result<()> {
        #[cfg(unix)]
        if log_file::in_forked_child() {
            use std::os::fd::FromRawFd;

            let descriptor = match self {
                Stream::Stdout => 1,
                Stream::Stderr => 2,
            };
            // SAFETY: the descriptor is that of a standard stream, and
            // `ManuallyDrop` leaves it open.
            let stream = unsafe { std::fs::File::from_raw_fd(descriptor) };
            return std::mem::ManuallyDrop::new(stream).write_all(record);
        }
        match self {
            Stream::Stdout => io::stdout().write_all(record),
            Stream::Stderr => io::stderr().write_all(record),
        }
    }
}

impl Write for Stream {
    /// Write one record, which the log layer gives in one call, with the
    /// interpreter released
    fn write(&mut self, record: &[u8]) -> io::Result<usize> {
        interpreter::wait(|| self.put(record))?;
        Ok(record.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The filter in `RUST_LOG`, or none where it is unset, empty or holds space
/// alone.
fn rust_log() -> Option<String> {
    std::env::var("RUST_LOG")
        .ok()
        .filter(|filter| !filter.trim().is_empty())
}

/// Set the engine's logging up with the settings the Python layer read
///
/// `logging_config.py` calls this once at the import of the package, unless
/// ZEUSDB_DISABLE_AUTO_LOGGING leaves the setup to the caller. `level` is a
/// level of the filter, and [`rust_log`], where there is one, goes ahead of it.
/// `target` is `stdout`, `stderr` or `file`, and `log_file` and `daily` are read
/// for `file` alone. Where that file cannot be opened, the records go to
/// stderr in the same format.
#[pyfunction(name = "_start_logging")]
pub fn start_logging(level: &str, json: bool, target: &str, log_file: PathBuf, daily: bool) {
    // Where the one setup has run, nothing is written or opened.
    if INIT.is_completed() {
        return;
    }
    let rust_log = rust_log();
    // `Filter::new` writes a line to stderr for each part of `RUST_LOG` that it
    // cannot read. On Windows, the question whether a stream is a terminal
    // waits for a write to the stream that another thread has begun.
    let (filter, colors) = interpreter::wait(|| {
        let filter = match &rust_log {
            Some(filter) => Filter::new(filter),
            None => create_env_filter(level),
        };
        (filter, !json && is_tty_with_color(target))
    });

    let rotation = if daily {
        LogRotation::Daily
    } else {
        LogRotation::Never
    };
    let mut started = None;
    set_up_once(|| {
        // What became of the file the `file` target names: open, or the cause
        // it could not be opened, and nothing for any other target.
        let opened = (target == "file").then(|| open_log_file(&log_file, rotation));

        let human = |colors| Form::Human { colors };
        let form = |colors| if json { Form::Json } else { human(colors) };
        match (&opened, target) {
            (Some(Ok(())), _) => install(filter, form(false), log_file::records),
            (_, "stdout") => install(filter, form(colors), || Stream::Stdout),
            _ => install(filter, form(colors), || Stream::Stderr),
        }
        started = Some(opened);
    });
    let Some(opened) = started else {
        return;
    };

    // Log a breadcrumb to confirm initialization (visible only if level allows)
    let format = if json { "json" } else { "human" };
    tracing::trace!(
        operation = "logging_init",
        format = %format,
        target = %target,
        rust_log_set = rust_log.is_some(),
        "ZeusDB logging initialized successfully"
    );

    // Name the destination when the target is a file, so the resolved path
    // is discoverable rather than inferred. Under daily rotation the
    // resolved name carries a date suffix and is not the name the caller
    // typed, which is the case this record exists for. Where the file
    // could not be opened, a warning names it, the cause and stderr.
    match &opened {
        Some(Ok(())) => tracing::info!(
            operation = "logging_init_file",
            rotation = %rotation.as_str(),
            log_file = %resolved_log_file_path(&log_file, rotation),
            "ZeusDB file logging writing to resolved path"
        ),
        Some(Err(cause)) => tracing::warn!(
            operation = "logging_init_file",
            log_file = %resolved_log_file_path(&log_file, rotation),
            error = %cause,
            "ZeusDB file logging cannot open the resolved path, so the engine's \
             records go to stderr. Set ZEUSDB_LOG_FILE to a file this process can \
             write"
        ),
        None => {}
    }
}

/// The filter `call` installs: [`rust_log`] where it parses, and `level`
/// otherwise, `info` where it is left out or empty. A `level` that does not parse,
/// or that is one word naming no level and no target of the engine's,
/// raises `ValueError` naming it, before the one initialization runs, so a
/// call that raises leaves logging as it was and a later call can still
/// initialize it.
fn requested_filter(call: &str, level: Option<&str>) -> PyResult<Filter> {
    if let Some(Ok(filter)) = rust_log().map(|text| Filter::try_new(&text)) {
        return Ok(filter);
    }
    let level = level.filter(|level| !level.is_empty()).unwrap_or("info");
    let refused = |cause: &dyn std::fmt::Display| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{} takes a level such as 'info' or a filter such as \
             'zeusdb_vector_database=debug', and cannot read '{}': {}.",
            call, level, cause
        ))
    };
    // A name of the table `ZEUSDB_LOG_LEVEL` is read through, such as
    // Python's `warning`, is that level, whatever its case and the space
    // around it, alone or as a piece of a filter between its commas, since
    // `EnvFilter` reads a piece as a level only where it is one of its own
    // level names. `EnvFilter` reads one word that is no level as a target
    // at every level, as it would read a misspelt level, so such a word is
    // refused unless it is the engine's own target or one under it. Any
    // other text is a filter.
    let text = level
        .split(',')
        .map(|piece| known_level(piece).unwrap_or(piece))
        .collect::<Vec<_>>()
        .join(",");
    if names_no_level(&text) {
        return Err(refused(&"it names no level"));
    }
    Filter::try_new(&text).map_err(|error| refused(&error))
}

/// The target of the engine's records, which each record carries or one
/// under it.
const ENGINE_TARGET: &str = "zeusdb_vector_database";

/// Whether `text` is one word that `EnvFilter` reads as a target and not
/// as a level, being no level name and no target of the engine's own.
fn names_no_level(text: &str) -> bool {
    let word = text.trim();
    !word.is_empty()
        && !word.contains(['=', ',', '['])
        && word
            .parse::<tracing_subscriber::filter::LevelFilter>()
            .is_err()
        && word != ENGINE_TARGET
        && !word
            .strip_prefix(ENGINE_TARGET)
            .is_some_and(|rest| rest.starts_with("::"))
}

/// Set up the engine's logging, as JSON on stdout.
///
/// The first import of the package sets logging up from the environment.
/// To set it up with this call instead, set
/// ``ZEUSDB_DISABLE_AUTO_LOGGING`` to ``1`` before that import. For the
/// records of ``get_logger()``, set up Python's ``logging``.
///
/// Args:
///     level (str, optional): The lowest level that is logged, which is
///         ``"trace"``, ``"debug"``, ``"info"``, ``"warning"``, or
///         ``"error"``. ``"off"`` logs nothing, and a filter such as
///         ``"zeusdb_vector_database=debug"`` fits too. The environment
///         variable ``RUST_LOG`` goes ahead of ``level``. Defaults to
///         ``None``, which is ``"info"``.
///
/// Returns:
///     bool: ``True`` if the call set logging up, or ``False`` if it was
///     set up before.
///
/// Raises:
///     TypeError: If ``level`` is not a ``str``.
///     ValueError: If ``level`` is unknown, such as ``"loud"``. Correct
///         it, and call ``init_logging()`` again.
///
/// Example:
///     >>> import os
///     >>> os.environ["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
///     >>> from zeusdb_vector_database import init_logging
///     >>> init_logging("warning")
///     True
#[pyfunction(name = "init_logging")]
#[pyo3(signature = (level = None))]
pub fn py_init_logging(level: Option<String>) -> PyResult<bool> {
    let filter = requested_filter("init_logging()", level.as_deref())?;
    let mut took_init = false;
    set_up_once(|| {
        took_init = true;
        install(filter, Form::Json, || Stream::Stdout);
    });
    Ok(took_init)
}

/// Set up the engine's logging, as JSON in a new file each day.
///
/// As for ``init_logging()``, set ``ZEUSDB_DISABLE_AUTO_LOGGING`` to
/// ``1`` before the first import of the package. The name of a file is
/// ``file_prefix`` with the UTC date after it, such as
/// ``zeusdb.2026-01-31``. To read it from the same process, call
/// ``shutdown_logging()`` first.
///
/// Args:
///     log_dir (str): The folder of the files. The call makes it where it
///         is missing.
///     level (str, optional): As in ``init_logging()``. Defaults to
///         ``None``, which is ``"info"``.
///     file_prefix (str, optional): The start of each file name. Defaults
///         to ``None``, which is ``"zeusdb"``.
///
/// Returns:
///     bool: ``True`` if the call set logging up, or ``False`` if it was
///     set up before.
///
/// Raises:
///     OSError: If the disk refuses the folder or the file. Pass a folder
///         that the process can write, and call ``init_file_logging()``
///         again.
///     TypeError: If an argument is not a ``str``.
///     ValueError: If ``log_dir`` is empty, or ``level`` is unknown.
///         Correct it, and call ``init_file_logging()`` again.
///
/// Example:
///     >>> import os
///     >>> os.environ["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
///     >>> from zeusdb_vector_database import init_file_logging
///     >>> init_file_logging("logs", level="warning", file_prefix="app")
///     True
#[pyfunction(name = "init_file_logging")]
#[pyo3(signature = (log_dir, level = None, file_prefix = None))]
pub fn py_init_file_logging(
    log_dir: String,
    level: Option<String>,
    file_prefix: Option<String>,
) -> Result<bool, PyEngineError> {
    // Input validation
    if log_dir.trim().is_empty() {
        return Err(Error::LogDirEmpty.into());
    }
    let filter = requested_filter("init_file_logging()", level.as_deref())?;

    // Where the one setup has run, nothing is made or opened. Otherwise the
    // folder and the file come before the setup, so a call that cannot make
    // the one or open the other raises OSError and leaves the setup to a
    // later call.
    if INIT.is_completed() {
        return Ok(false);
    }
    std::fs::create_dir_all(&log_dir).map_err(|error| {
        pyo3::exceptions::PyOSError::new_err(format!(
            "init_file_logging() cannot make the folder {}: {}.",
            log_dir, error
        ))
    })?;
    let file_prefix = file_prefix.as_deref().unwrap_or("zeusdb");
    let place = Place::new(Path::new(&log_dir), file_prefix, Rotation::DAILY);
    let file = place.open().map_err(|cause| {
        pyo3::exceptions::PyOSError::new_err(format!(
            "init_file_logging() cannot open a log file in {}: {}.",
            log_dir, cause
        ))
    })?;

    let mut took_init = false;
    set_up_once(|| {
        took_init = true;
        log_file::start(place, file);

        install(filter, Form::Json, log_file::records);
    });
    Ok(took_init)
}

/// Return whether logging is set up.
///
/// Returns:
///     bool: ``True`` after the import of the package. Where
///     ``ZEUSDB_DISABLE_AUTO_LOGGING`` turns the automatic setup off,
///     ``True`` after ``init_logging()`` or ``init_file_logging()``.
#[pyfunction]
pub fn is_logging_initialized() -> bool {
    INIT.is_completed()
}

/// The dependencies whose records the default filter holds at `warn`,
/// whatever level the engine's own records run at. Each is a package in the
/// workspace's lock file; see `every_quieted_crate_is_in_the_lock_file`.
const QUIETED_CRATES: [&str; 3] = ["rayon", "pyo3", "serde_json"];

/// Create environment filter with intelligent defaults for dependencies
fn create_env_filter(level: &str) -> Filter {
    let mut directives = format!("zeusdb_vector_database={}", level);
    for name in QUIETED_CRATES {
        directives.push_str(&format!(",{}=warn", name));
    }
    Filter::new(&directives)
}

/// The level a name names, whatever its case and the space around it, or
/// `None` for a text that names no level
///
/// Python's `logging` names the level `WARNING` and `CRITICAL`, and
/// `tracing`'s `EnvFilter` names it `warn` and has no critical at all. Both
/// spellings of each level are one level here and in `_LEVEL_ALIASES` of
/// `logging_config.py`, through which `ZEUSDB_LOG_LEVEL` is read.
fn known_level(log_level: &str) -> Option<&'static str> {
    match log_level.trim().to_lowercase().as_str() {
        "trace" => Some("trace"),
        "debug" => Some("debug"),
        "info" => Some("info"),
        "warn" | "warning" => Some("warn"),
        "error" | "err" | "critical" | "fatal" => Some("error"),
        "off" | "none" | "silent" => Some("off"),
        _ => None,
    }
}

/// How the `file` target rotates
///
/// `never` is the default, so `ZEUSDB_LOG_FILE` names the file that is written
/// and the Python and Rust layers write the same one. `daily` routes to the
/// rolling appender, which reads the value as a directory plus a base name and
/// appends the date, so each day's records go to a file of their own, and
/// nothing here limits how many of those files are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogRotation {
    Never,
    Daily,
}

impl LogRotation {
    fn as_str(self) -> &'static str {
        match self {
            LogRotation::Never => "never",
            LogRotation::Daily => "daily",
        }
    }

    /// The suffix the appender appends to the base filename, if any
    fn filename_suffix(self) -> String {
        match self {
            LogRotation::Never => String::new(),
            // tracing-appender formats a DAILY rotation as `{base}.{YYYY-MM-DD}`
            // against the UTC date.
            LogRotation::Daily => format!(".{}", zeusdb_vector_core::Timestamp::now().to_date()),
        }
    }
}

/// The folder and the name of the file `path` names, or `None` where it
/// names a folder and so no file
///
/// A path names a folder where its last part is empty, `.` or `..`, read
/// from its text before `Path::components` drops a trailing separator and a
/// trailing `.`, where it holds no name, being a root or a drive, or where
/// it is a folder that exists, beside which daily rotation would otherwise
/// write a dated file. A bare name is in the working folder.
/// `_names_a_folder` in `logging_config.py` keeps the same rule, so the two
/// layers refuse the same paths.
fn file_in_folder(path: &Path) -> Option<(&Path, &OsStr)> {
    let text = path.as_os_str().as_encoded_bytes();
    let last = text
        .rsplit(|&byte| std::path::is_separator(char::from(byte)))
        .next()
        .unwrap_or_default();
    if matches!(last, b"" | b"." | b"..") || path.is_dir() {
        return None;
    }
    let name = path.file_name()?;
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Some((directory, name))
}

/// Open the log file the caller named and start to write it, or give the
/// cause it cannot be opened
///
/// Under the rotation `never`, `path` is the file. Under `daily` it is a folder
/// and a base name, and the name of each day's file is the base name with the
/// date behind it.
///
/// A path that names a folder, by `file_in_folder`, names no file, so it is
/// refused with the cause `is a directory` before any folder is made or file
/// opened, as the Python layer refuses it.
fn open_log_file(path: &Path, rotation: LogRotation) -> Result<(), String> {
    let Some((directory, filename)) = file_in_folder(path) else {
        return Err(io::ErrorKind::IsADirectory.to_string());
    };
    // The appender takes a name that is Unicode.
    let Some(filename) = filename.to_str() else {
        return Err(io::ErrorKind::InvalidFilename.to_string());
    };

    // A folder this process cannot make is returned as the cause the setup
    // warns of before it falls back to stderr.
    std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;

    let rotation = match rotation {
        LogRotation::Never => Rotation::NEVER,
        LogRotation::Daily => Rotation::DAILY,
    };
    let place = Place::new(directory, filename, rotation);
    // A file this process cannot open falls back to stderr with its cause, as
    // a folder it cannot make does.
    let file = place.open()?;
    log_file::start(place, file);
    Ok(())
}

/// The file the `file` target resolves to, absolute where that can be worked out
///
/// Emitted at startup so the destination is discoverable from the logs rather
/// than by guessing. Under `daily` this carries the date suffix, which is the
/// case where the resolved name differs from the one the caller typed. A path
/// that names a folder is given as that folder, absolute where it exists,
/// since no file is written for it.
fn resolved_log_file_path(path: &Path, rotation: LogRotation) -> String {
    let Some((directory, name)) = file_in_folder(path) else {
        return std::fs::canonicalize(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .to_string_lossy()
            .into_owned();
    };
    let mut filename = name.to_os_string();
    filename.push(rotation.filename_suffix());

    match std::fs::canonicalize(directory) {
        Ok(dir) => dir.join(&filename).to_string_lossy().into_owned(),
        // The directory could not be canonicalized, which is not a reason to
        // report the name the caller typed when rotation has changed it.
        Err(_) => path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(|parent| parent.join(&filename))
            .unwrap_or_else(|| PathBuf::from(&filename))
            .to_string_lossy()
            .into_owned(),
    }
}

/// Check if output is a TTY and colors should be used
///
/// Any `target` but `stdout` is read as stderr, which takes the records where
/// the log file does not open.
///
/// `std::io::IsTerminal` answers through `isatty` on unix and
/// `GetConsoleMode` plus the msys named pipe check on Windows. A redirected
/// stream fails that check and reports false.
fn is_tty_with_color(target: &str) -> bool {
    // Respect NO_COLOR environment variable
    if std::env::var("NO_COLOR").is_ok() {
        return false;
    }

    match target {
        "stdout" => io::stdout().is_terminal(),
        _ => io::stderr().is_terminal(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log_spans::tests::{alone, with_log};

    /// Set logging up as the import of the package does with no variable set.
    fn start() {
        let _alone = alone();
        start_logging("warn", false, "stderr", PathBuf::from("zeusdb.log"), false);
    }

    #[test]
    fn test_auto_init_idempotent() {
        start();
        start(); // Should not panic
    }

    #[test]
    fn test_env_filter_creation() {
        use tracing_subscriber::prelude::*;

        // Asserts on what the filter admits, not on its Debug rendering. The
        // Debug form of EnvFilter is a derived, unstable representation and
        // carries no compatibility promise across tracing-subscriber releases.
        let subscriber = Spans.with(create_env_filter("debug"));

        with_log(subscriber, || {
            // The crate target is configured at the requested level, so debug
            // and everything above it is admitted.
            assert!(tracing::event_enabled!(
                target: "zeusdb_vector_database",
                tracing::Level::DEBUG
            ));
            assert!(tracing::event_enabled!(
                target: "zeusdb_vector_database",
                tracing::Level::ERROR
            ));

            // Trace sits below the requested level and is rejected.
            assert!(!tracing::event_enabled!(
                target: "zeusdb_vector_database",
                tracing::Level::TRACE
            ));

            // Dependency targets stay pinned at warn regardless of the level
            // asked for, which is the point of the noise-suppressing directives.
            assert!(!tracing::event_enabled!(
                target: "rayon",
                tracing::Level::INFO
            ));
            assert!(tracing::event_enabled!(
                target: "rayon",
                tracing::Level::WARN
            ));
        });
    }

    /// Every crate the default filter quiets is a package the workspace's
    /// lock file holds, so no directive names a crate the engine does not
    /// depend on.
    #[test]
    fn every_quieted_crate_is_in_the_lock_file() {
        let lock = include_str!("../../../Cargo.lock");
        for name in QUIETED_CRATES {
            let entry = format!("name = \"{}\"", name);
            assert!(
                lock.lines().any(|line| line == entry),
                "{name} is not a package in Cargo.lock"
            );
        }
    }

    #[test]
    fn test_init_status_check() {
        // Before any init
        let _was_initialized = is_logging_initialized();

        // After init
        start();
        let now_initialized = is_logging_initialized();

        // Should show state change (or already was initialized)
        assert!(now_initialized);
    }

    /// A path whose last part is empty, `.` or `..`, a root, a drive and a
    /// folder that exists name a folder and so no file, and a path that ends
    /// in a name names that file in its parent, or in the working folder
    /// where it has none, on every system.
    #[test]
    fn a_path_that_names_a_folder_names_no_file() {
        let folder = std::env::temp_dir().join(format!("zeusdb-log-folder-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let existing = folder.to_string_lossy().into_owned();
        for text in [
            ".",
            "..",
            "logs/",
            "logs/.",
            "logs/..",
            "a/b/..",
            "/",
            existing.as_str(),
        ] {
            assert_eq!(file_in_folder(Path::new(text)), None, "{text}");
        }
        assert_eq!(
            file_in_folder(Path::new("app.log")),
            Some((Path::new("."), OsStr::new("app.log")))
        );
        assert_eq!(
            file_in_folder(Path::new("logs/app.log")),
            Some((Path::new("logs"), OsStr::new("app.log")))
        );
        // A backslash separates on Windows alone, and a drive is Windows' own.
        if cfg!(windows) {
            for text in ["logs\\", "logs\\.", "C:\\", "C:", "\\\\server\\share\\"] {
                assert_eq!(file_in_folder(Path::new(text)), None, "{text}");
            }
        } else {
            assert_eq!(
                file_in_folder(Path::new("logs\\")),
                Some((Path::new("."), OsStr::new("logs\\")))
            );
        }
        std::fs::remove_dir(&folder).unwrap();
    }
}
