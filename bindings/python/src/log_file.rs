//! The engine's log file: the thread that writes it, its close, and what a
//! child process does with it.
//!
//! In the process that opens the file, a record goes to a queue, and one
//! thread writes each record of the queue to the file.
//!
//! A child forked from that process does not have the thread. It takes the open
//! file over and starts a thread of its own at its first record. The records in
//! its copy of the queue are the parent's to write.
//!
//! A child can end with no hook of `atexit` run, so a call in it waits until the
//! file has the record. A child that opens the file itself does so as well. Such
//! a child is one forked after the import of the module, or one that
//! `multiprocessing` started.
//!
//! Each wait for the thread ends, also where the file takes nothing. See
//! [`Output::wait_for`].
//!
//! The file is open to add to its end alone. The system puts each record whole
//! at the end, whatever another handle or another process writes there.
//!
//! No lock here is held while Python code runs.

use pyo3::prelude::*;
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use zeusdb_vector_core::Process;

use crate::thread_state::{AtomicId, Id};
use crate::{interpreter, thread_state};

/// The records the queue holds. A record that finds it full waits for a place.
const QUEUED_RECORDS: usize = 128_000;

/// The records the queue of a child holds, which are those that the file has
/// not taken after a wait.
const QUEUED_IN_A_CHILD: usize = 1_000;

/// A wait gives up once the system has held one call for the file for this long.
/// The time in which the thread of the call has a processor or waits for one
/// does not count, where [`thread_state::is_scheduled`] tells.
const LONGEST_STALL: Duration = Duration::from_secs(1);

/// How long a wait for the file lasts at most while no call to the system for
/// the file begins or ends. The thread that writes the file has a processor or
/// waits for one then, or the system has ended it, as Windows does to each other
/// thread at the end of a process.
const LONGEST_ABSENCE: Duration = Duration::from_secs(30);

/// How much of one turn of a wait counts at most. A turn lasts longer where the
/// thread that waits has no processor itself. At least this much of a call goes
/// by between two looks at its thread.
const LONGEST_TURN: Duration = Duration::from_millis(100);

/// What the queue hands to the thread.
enum Queued {
    /// One record, as it stands in the file.
    Record(Vec<u8>),
    /// One record of a child, with what the thread drops once the file has it.
    Awaited(Box<(Vec<u8>, Tell)>),
    /// Every record before this one is written. The thread closes the file and
    /// ends.
    End,
}

/// `clippy.toml` disallows the standard `Mutex` for a lock on the index. This
/// is not one. It is held for one write of the log file or for its close, and
/// nothing takes a lock on the index while it is held.
#[allow(clippy::disallowed_types)]
type Mutex<T> = std::sync::Mutex<T>;

/// Lock `mutex`, also where a thread panicked inside it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Lock `mutex` as [`lock`] does, or give none where a thread holds it.
fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(held) => Some(held),
        Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Whether the file has one record of a child. Each record has its own.
#[derive(Default)]
struct Taken {
    taken: Mutex<bool>,
    changed: Condvar,
}

impl Taken {
    /// Wait until the file has the record, for `longest` at most.
    fn wait(&self, longest: Duration) {
        let taken = lock(&self.taken);
        if !*taken {
            let _ = self.changed.wait_timeout(taken, longest);
        }
    }

    fn is_taken(&self) -> bool {
        *lock(&self.taken)
    }
}

/// Tells a [`Taken`] once it is dropped.
struct Tell(Arc<Taken>);

impl Drop for Tell {
    fn drop(&mut self) {
        *lock(&self.0.taken) = true;
        self.0.changed.notify_all();
    }
}

/// The log file, up to its close.
enum File {
    /// The first record opens it here.
    At(Place),
    Open(Box<dyn Write + Send>),
    /// The thread has closed it, and [`LogFile::close`] has yet to say so.
    Closed,
}

impl File {
    fn open(file: impl Write + Send + 'static) -> Self {
        Self::Open(Box::new(file))
    }
}

/// What a process writes its records through.
struct Output {
    /// The file, or none after its close and where it does not open.
    file: Mutex<Option<File>>,
    /// How many times a call to the system for the file has begun or ended. The
    /// number is odd while one goes on.
    calls: AtomicUsize,
    /// The thread of the last of these calls.
    caller: AtomicId,
    /// What `calls` was where a wait last gave up. It is `usize::MAX` up to
    /// then.
    gave_up_at: AtomicUsize,
}

/// The file while a call to the system for it goes on.
struct Call<'a> {
    file: MutexGuard<'a, Option<File>>,
    calls: &'a AtomicUsize,
}

impl Call<'_> {
    /// Write `record` to the file, up to its close.
    fn write(mut self, record: &[u8]) {
        if let Some(File::At(place)) = &*self.file {
            *self.file = place.open().ok().map(File::open);
        }
        if let Some(File::Open(file)) = &mut *self.file {
            // The appender panics where it can neither make the next file nor say
            // so on stderr. It writes to the file it has from then on.
            let mut write = || catch_unwind(AssertUnwindSafe(|| file.write_all(record)));
            if write().is_err() {
                let _ = write();
            }
        }
    }

    /// Close the file at the end of the thread.
    fn end(mut self) {
        if matches!(&*self.file, Some(File::Open(_))) {
            *self.file = Some(File::Closed);
        }
    }

    /// Close the file, and give whether this call or the end of the thread
    /// closed it.
    fn close(mut self) -> bool {
        let file = self.file.take();
        matches!(file, Some(File::Open(_) | File::Closed))
    }
}

impl Drop for Call<'_> {
    /// The call ends, and the lock on the file goes after it.
    fn drop(&mut self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
    }
}

impl Output {
    /// Begin a call of `thread` to the system for the file, which ends with what
    /// this gives.
    fn call(&self, thread: Id) -> Call<'_> {
        self.call_with(lock(&self.file), thread)
    }

    /// Begin a call of the calling thread as [`Output::call`] does, or give none
    /// where a thread is in one.
    fn try_call(&self) -> Option<Call<'_>> {
        try_lock(&self.file).map(|file| self.call_with(file, thread_state::current()))
    }

    fn call_with<'a>(&'a self, file: MutexGuard<'a, Option<File>>, thread: Id) -> Call<'a> {
        self.caller.store(thread, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Call {
            file,
            calls: &self.calls,
        }
    }

    /// Make `attempt` until it gives a value, and give that value. `pause` waits
    /// about a millisecond between two attempts.
    ///
    /// Where the system holds one call for the file for [`LONGEST_STALL`], the
    /// wait gives up and gives none. It does so as well where no call begins or
    /// ends for [`LONGEST_ABSENCE`]. Each other wait then gives up after one
    /// attempt, until a call ends or begins.
    fn wait_for<T>(
        &self,
        pause: impl Fn(Duration),
        mut attempt: impl FnMut() -> Option<T>,
    ) -> Option<T> {
        let mut calls = self.calls.load(Ordering::Relaxed);
        let mut turn = Instant::now();
        // How long `calls` has stayed the same, for how much of that the system
        // held the call, and how much came after the last look at its thread.
        let [mut waited, mut held, mut unseen] = [Duration::ZERO; 3];
        loop {
            let value = attempt();
            if value.is_some() {
                return value;
            }
            let passed = turn.elapsed().min(LONGEST_TURN);
            turn = Instant::now();
            waited += passed;
            unseen += passed;
            let now = self.calls.load(Ordering::Relaxed);
            if now != calls {
                calls = now;
                [waited, held, unseen] = [Duration::ZERO; 3];
            }
            if calls % 2 == 1 && unseen >= LONGEST_TURN {
                if !thread_state::is_scheduled(self.caller.load(Ordering::Relaxed)) {
                    held += unseen;
                }
                unseen = Duration::ZERO;
            }
            if held >= LONGEST_STALL || waited >= LONGEST_ABSENCE {
                self.gave_up_at.store(calls, Ordering::Relaxed);
            }
            if self.gave_up_at.load(Ordering::Relaxed) == calls {
                return None;
            }
            pause(Duration::from_millis(1));
        }
    }
}

/// Where the log file is, and when a new one starts.
#[derive(Clone)]
pub(crate) struct Place {
    folder: PathBuf,
    name: String,
    rotation: Rotation,
}

impl Place {
    /// The place of the file `name` in `folder`. A later change of the working
    /// folder does not move it.
    pub(crate) fn new(folder: &Path, name: &str, rotation: Rotation) -> Self {
        Self {
            // Where the working folder is gone, the folder stays as it is given.
            folder: std::path::absolute(folder).unwrap_or_else(|_| folder.to_path_buf()),
            name: name.to_string(),
            rotation,
        }
    }

    /// Open the file to add to its end alone, or give the cause it cannot be
    /// opened.
    pub(crate) fn open(&self) -> Result<RollingFileAppender, String> {
        RollingFileAppender::builder()
            .rotation(self.rotation.clone())
            .filename_prefix(&*self.name)
            .build(&self.folder)
            .map_err(|error| {
                std::error::Error::source(&error)
                    .map_or_else(|| error.to_string(), |source| source.to_string())
            })
    }
}

/// The log file as one process has it.
struct LogFile {
    process: Process,
    place: Place,
    output: Arc<Output>,
    /// Whether this process is a child, whose calls wait for their records.
    child: bool,
    /// The queue, from the start of its thread on. It is set under the lock on
    /// `thread`.
    queue: OnceLock<SyncSender<Queued>>,
    /// The thread that writes the records of the queue, up to the close.
    thread: Mutex<Option<JoinHandle<()>>>,
    /// Whether a close has begun. A later record is dropped.
    closed: AtomicBool,
    /// The log file as a child forked from this process has it, in that child.
    /// It is set under `handing_over`.
    in_child: OnceLock<Box<LogFile>>,
    handing_over: Mutex<()>,
}

impl LogFile {
    /// The log file of this process, being a child where `child` is true, with
    /// no thread yet.
    fn new(place: Place, file: Option<File>, child: bool) -> Self {
        Self {
            process: Process::current(),
            place,
            output: Arc::new(Output {
                file: Mutex::new(file),
                calls: AtomicUsize::new(0),
                caller: AtomicId::new(0),
                gave_up_at: AtomicUsize::new(usize::MAX),
            }),
            child,
            queue: OnceLock::new(),
            thread: Mutex::new(None),
            closed: AtomicBool::new(false),
            in_child: OnceLock::new(),
            handing_over: Mutex::new(()),
        }
    }

    /// The end of the chain of `in_child` that starts at `self`.
    fn last(&self) -> &Self {
        let mut last = self;
        while let Some(next) = last.in_child.get() {
            last = next;
        }
        last
    }

    /// The log file as this process has it, being the process of `self` or one
    /// forked from it.
    fn own(&self) -> &Self {
        let last = self.last();
        if last.process == Process::current() {
            return last;
        }
        last.hand_over()
    }

    /// Hand the log file over to this process, a child forked from that of
    /// `self`, and give it as the child has it.
    ///
    /// The child goes on with the open file. Where a thread of the parent was
    /// inside a write at the fork, nothing in the child lets the lock on the
    /// file go, so the first record of the child opens the file again. A child
    /// that cannot open it drops its records, and so does one forked after the
    /// close. Nothing here waits for the parent.
    fn hand_over(&self) -> &Self {
        let _alone = lock(&self.handing_over);
        self.in_child.get_or_init(|| {
            let closed = self.closed.load(Ordering::Relaxed);
            let file = match try_lock(&self.output.file) {
                Some(mut file) => file.take().filter(|file| !matches!(file, File::Closed)),
                None if closed => None,
                None => Some(File::At(self.place.clone())),
            };
            Box::new(Self {
                closed: AtomicBool::new(closed),
                ..Self::new(self.place.clone(), file, true)
            })
        })
    }

    /// Lock `thread`, or give none where [`Output::wait_for`] gives up.
    fn thread(&self) -> Option<MutexGuard<'_, Option<JoinHandle<()>>>> {
        self.output
            .wait_for(std::thread::sleep, || try_lock(&self.thread))
    }

    /// The queue, after the start of its thread where none has run. It gives none
    /// after a close, where the system starts no thread, and where
    /// [`Output::wait_for`] gives up.
    fn queue(&self) -> Option<&SyncSender<Queued>> {
        if let Some(queue) = self.queue.get() {
            return Some(queue);
        }
        let mut thread = self.thread()?;
        if self.queue.get().is_none() && !self.closed.load(Ordering::Relaxed) {
            let places = if self.child {
                QUEUED_IN_A_CHILD
            } else {
                QUEUED_RECORDS
            };
            let (queue, started) = start_thread(Arc::clone(&self.output), places).ok()?;
            *thread = Some(started);
            let _ = self.queue.set(queue);
        }
        self.queue.get()
    }

    /// Take one record, and wait for the file with the interpreter released.
    ///
    /// A record that finds the queue full waits for a place, and is dropped
    /// where [`Output::wait_for`] gives up. It is dropped as well after a close
    /// has begun, and where the file cannot take it.
    fn take(&self, record: &[u8]) {
        if self.closed.load(Ordering::Relaxed) {
            return;
        }
        if self.child {
            return interpreter::wait(|| self.take_in_child(record));
        }
        let Some(queue) = self.queue.get() else {
            return;
        };
        let mut put = put(queue, Queued::Record(record.to_vec()));
        if put().is_none() {
            interpreter::wait(|| self.output.wait_for(std::thread::sleep, put));
        }
    }

    /// Take one record of a child, and wait until the file has it.
    ///
    /// Where [`Output::wait_for`] gives up, the record stays in the queue. Where
    /// the system starts no thread, the child writes the record itself, which
    /// lasts for as long as the system holds the write.
    fn take_in_child(&self, record: &[u8]) {
        let Some(queue) = self.queue() else {
            let call = || self.output.try_call();
            if let Some(call) = self.output.wait_for(std::thread::sleep, call) {
                call.write(record);
            }
            return;
        };
        let taken = Arc::new(Taken::default());
        let tell = Tell(Arc::clone(&taken));
        let mut put = put(queue, Queued::Awaited(Box::new((record.to_vec(), tell))));
        self.output.wait_for(
            |pause| taken.wait(pause),
            || put().filter(|()| taken.is_taken()),
        );
    }

    /// Write every record that waits, end the thread and close the file, and
    /// give whether this call closed it.
    ///
    /// Where [`Output::wait_for`] gives up, the call gives none. A later call
    /// goes on from there. A second call at the same time waits for the first,
    /// and gives up as it does. Nothing waits for the system to end the thread.
    ///
    /// Where no thread has run or it panicked, the call closes the file itself,
    /// which lasts for as long as the system holds the close.
    fn close(&self) -> Option<bool> {
        self.closed.store(true, Ordering::Relaxed);
        let mut thread = self.thread()?;
        let attempt = || match (self.queue.get(), &*thread) {
            (Some(queue), Some(thread)) if !thread.is_finished() => {
                // A queue that is full takes this in a later turn.
                let _ = queue.try_send(Queued::End);
                None
            }
            _ => {
                let call = self.output.try_call()?;
                *thread = None;
                Some(call.close())
            }
        };
        self.output.wait_for(std::thread::sleep, attempt)
    }
}

/// Start the thread that writes each record of a queue of `places` to `output`,
/// and give the queue and the thread.
fn start_thread(
    output: Arc<Output>,
    places: usize,
) -> io::Result<(SyncSender<Queued>, JoinHandle<()>)> {
    let (queue, queued) = sync_channel(places);
    let thread = std::thread::Builder::new()
        .name("zeusdb-log".to_string())
        .spawn(move || {
            let this = thread_state::current();
            loop {
                match queued.recv() {
                    Ok(Queued::Record(record)) => output.call(this).write(&record),
                    Ok(Queued::Awaited(record)) => output.call(this).write(&record.0),
                    Ok(Queued::End) => break output.call(this).end(),
                    Err(_) => break,
                }
            }
        })?;
    Ok((queue, thread))
}

/// Give what puts `item` in `queue`. Each call tries once, and gives none for as
/// long as the queue is full.
fn put(queue: &SyncSender<Queued>, item: Queued) -> impl FnMut() -> Option<()> + '_ {
    let mut waiting = Some(item);
    move || {
        // The queue has it, or drops it where the thread has ended.
        if let Some(item) = waiting.take() {
            if let Err(TrySendError::Full(item)) = queue.try_send(item) {
                waiting = Some(item);
            }
        }
        waiting.is_none().then_some(())
    }
}

/// The log file as the process that opened it has it.
static LOG_FILE: OnceLock<LogFile> = OnceLock::new();

/// The process that imported the module, and whether `multiprocessing` started
/// it.
static IMPORTER: OnceLock<(Process, bool)> = OnceLock::new();

/// Whether this process is a child forked from the one that imported the
/// module.
#[cfg(unix)]
pub(crate) fn in_forked_child() -> bool {
    IMPORTER
        .get()
        .is_some_and(|(importer, _)| *importer != Process::current())
}

/// Find out at the import of the module whether `multiprocessing` started this
/// process. One that it started has a parent process there, or is still at the
/// import of its main module, which `_inheriting` marks.
pub(crate) fn find_parent(py: Python<'_>) {
    let started = || -> PyResult<bool> {
        let modules = py.import("sys")?.getattr("modules")?;
        let process = modules.get_item("multiprocessing.process")?;
        Ok(!process.call_method0("parent_process")?.is_none()
            || process
                .call_method0("current_process")?
                .hasattr("_inheriting")?)
    };
    IMPORTER.get_or_init(|| (Process::current(), started().unwrap_or(false)));
}

/// Make `file`, which `place` opened, the log file of this process. The one
/// setup of the engine's logging calls this once. The process that imported the
/// module queues its records, unless `multiprocessing` started it.
pub(crate) fn start(place: Place, file: RollingFileAppender) {
    let child = IMPORTER.get() != Some(&(Process::current(), false));
    let log_file = LOG_FILE.get_or_init(|| LogFile::new(place, Some(File::open(file)), child));
    if !child {
        log_file
            .queue()
            .expect("the thread that writes the log file starts");
    }
}

/// Take the log file over in a child just forked, while it has one thread. A
/// child in which no hook runs takes it over at its first record.
pub(crate) fn take_over() {
    if let Some(file) = LOG_FILE.get() {
        file.last().hand_over();
    }
}

/// Where the engine's log layer writes its records for the log file.
pub(crate) struct Records;

/// Give the log layer what it writes a record to.
pub(crate) fn records() -> Records {
    Records
}

impl Write for Records {
    /// Take one record, which the log layer writes in one call.
    fn write(&mut self, record: &[u8]) -> io::Result<usize> {
        if let Some(file) = LOG_FILE.get() {
            file.own().take(record);
        }
        Ok(record.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Write every record that waits and close the log file, and give whether this
/// closed it, or `None` where it gave up, as [`LogFile::close`] does. A
/// record that comes later is dropped. A forked child closes its own copy of the
/// file alone.
///
/// `shutdown_logging()` and the hook of `atexit` call this. The interpreter is
/// released while it waits for the thread.
#[pyfunction(name = "_close_log_file")]
pub fn close(py: Python<'_>) -> Option<bool> {
    interpreter::release(py, || {
        LOG_FILE
            .get()
            .map_or(Some(false), |file| file.own().close())
    })
}

/// Open `path` to add to its end alone, making the file where there is none,
/// and give the handle, which the caller closes.
///
/// Windows puts each write through such a handle at the end of the file in one
/// step.
#[cfg(windows)]
#[pyfunction(name = "_append_handle")]
pub fn append_handle(path: PathBuf) -> PyResult<isize> {
    use std::os::windows::io::IntoRawHandle;

    let file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    Ok(file.into_raw_handle() as isize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::mpsc::{channel, RecvTimeoutError};

    /// A new folder for the test `name`, which removes it.
    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("zeusdb-log-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// The log file `engine.log` in `folder`, open and with no thread yet, as
    /// this process has it, being a child where `child` is true.
    fn opened(folder: &Path, child: bool) -> LogFile {
        let place = Place::new(folder, "engine.log", Rotation::NEVER);
        let file = File::open(place.open().unwrap());
        LogFile::new(place, Some(file), child)
    }

    /// The log file `engine.log` in `folder` as [`opened`] gives it, which makes
    /// `first` ahead of each write to the system.
    fn opened_with(
        folder: &Path,
        child: bool,
        first: impl FnMut() + Send + 'static,
    ) -> Arc<LogFile> {
        struct With<F>(F, RollingFileAppender);
        impl<F: FnMut()> Write for With<F> {
            fn write(&mut self, record: &[u8]) -> io::Result<usize> {
                (self.0)();
                self.1.write(record)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.1.flush()
            }
        }
        let log_file = opened(folder, child);
        let file = log_file.place.open().unwrap();
        *lock(&log_file.output.file) = Some(File::open(With(first, file)));
        Arc::new(log_file)
    }

    /// The log file `engine.log` in `folder`, open and with a queue, as
    /// `process` has it.
    fn of(process: Process, folder: &Path) -> LogFile {
        let log_file = LogFile {
            process,
            ..opened(folder, false)
        };
        log_file.queue().unwrap();
        log_file
    }

    /// Begin a call for the file of `output` that the system holds up to the drop
    /// of what this gives. No thread has the ID that the call has here.
    fn hold(output: &Output) -> Call<'_> {
        output.call(Id::MAX)
    }

    const A_MINUTE: Duration = Duration::from_secs(60);

    /// What `work` gives, where it ends within `longest`. This counts each turn of
    /// its wait as [`Output::wait_for`] does.
    fn within<T: Send + 'static>(
        longest: Duration,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (say, said) = channel();
        std::thread::spawn(move || say.send(work()));
        let mut waited = Duration::ZERO;
        loop {
            let turn = Instant::now();
            match said.recv_timeout(Duration::from_millis(10)) {
                Err(RecvTimeoutError::Timeout) => waited += turn.elapsed().min(LONGEST_TURN),
                given => return given.unwrap(),
            }
            assert!(waited < longest, "the work goes on for {waited:?}");
        }
    }

    fn within_a_minute<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
        within(A_MINUTE, work)
    }

    /// Close `log_file`, again for as long as the close gives up, and give what
    /// the last one gives. The system can hold a write for longer than a close
    /// waits for it.
    fn close(log_file: &LogFile) -> bool {
        let began = Instant::now();
        loop {
            if let Some(closed) = log_file.close() {
                return closed;
            }
            assert!(began.elapsed() < A_MINUTE);
            std::thread::yield_now();
        }
    }

    fn gave_up_at(log_file: &LogFile) -> usize {
        log_file.output.gave_up_at.load(Ordering::Relaxed)
    }

    /// Have `log_file` take `record`, and give whether the wait for it gave up.
    /// It has then waited for [`LONGEST_STALL`], and this waits until `written` is
    /// true and the write has ended.
    fn take(log_file: &LogFile, record: &str, written: impl Fn() -> bool) -> bool {
        let (began, before) = (Instant::now(), gave_up_at(log_file));
        log_file.take(record.as_bytes());
        if gave_up_at(log_file) == before {
            return false;
        }
        assert!(began.elapsed() >= LONGEST_STALL);
        while !written() {
            assert!(began.elapsed() < A_MINUTE);
            std::thread::yield_now();
        }
        drop(lock(&log_file.output.file));
        true
    }

    /// After the close, each record of the queue is in the file once and in
    /// order, and no later record is. The close gives true once.
    #[test]
    fn each_queued_record_is_written_once_and_none_after_the_close() {
        let folder = folder("queue");
        let log_file = of(Process::current(), &folder);
        let lines: Vec<_> = (0..1000).map(|number| format!("record {number}")).collect();
        for line in &lines {
            log_file.take(format!("{line}\n").as_bytes());
        }
        assert!(close(&log_file));
        assert_eq!(log_file.close(), Some(false));
        log_file.take(b"after the close\n");
        let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
        assert_eq!(written.lines().collect::<Vec<_>>(), lines);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A close gives up on a file that takes no record, with one record in the
    /// queue and with a queue that is full, and leaves the file open. Any number
    /// of closes costs one wait. A later record is dropped. Once the file takes
    /// records, a close writes all that waited.
    #[test]
    fn a_close_gives_up_on_a_file_that_takes_no_record() {
        for records in [1, QUEUED_RECORDS + 1] {
            let folder = folder("stalled");
            let log_file = Arc::new(of(Process::current(), &folder));
            let held = hold(&log_file.output);
            let began = Instant::now();
            for _ in 0..records {
                log_file.take(b"waited\n");
            }
            let closing = Arc::clone(&log_file);
            within_a_minute(move || {
                for _ in 0..1000 {
                    assert_eq!(closing.close(), None, "the close of {records} records");
                }
            });
            assert!(began.elapsed() >= LONGEST_STALL);
            assert!(held.file.is_some(), "the file is open");
            log_file.take(b"after the close\n");
            drop(held);
            let closing = Arc::clone(&log_file);
            assert!(within_a_minute(move || close(&closing)));
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            assert!(written.lines().all(|line| line == "waited"));
            assert!((records.min(QUEUED_RECORDS)..=records).contains(&written.lines().count()));
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// The records that find the queue full cost one wait in all where the file
    /// takes none, and are dropped. Once the file takes records, each record
    /// waits for its place, and is dropped only where that wait gives up. Each
    /// that the file has is there once and in order.
    #[test]
    fn a_record_waits_for_a_place_for_as_long_as_the_file_takes_records() {
        let folder = folder("full");
        let log_file = Arc::new(of(Process::current(), &folder));
        let held = hold(&log_file.output);
        let taking = Arc::clone(&log_file);
        within_a_minute(move || {
            for _ in 0..QUEUED_RECORDS + 1000 {
                taking.take(b"before\n");
            }
        });
        drop(held);
        let numbers = 0..QUEUED_RECORDS;
        let lines: Vec<_> = numbers.map(|number| number.to_string()).collect();
        let (taking, given) = (Arc::clone(&log_file), lines.clone());
        let dropped = within_a_minute(move || {
            let gave_up = |line: &String| take(&taking, &format!("{line}\n"), || true);
            given.into_iter().filter(|line| gave_up(line)).count()
        });
        assert!(close(&log_file));
        let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
        let after: Vec<_> = written.lines().filter(|line| *line != "before").collect();
        let mut given = lines.iter();
        assert!(after.iter().all(|line| given.any(|one| one == line)));
        assert_eq!(after.len(), lines.len() - dropped);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A record of a child, a record that finds the queue full and a close each
    /// wait for a thread that comes to its next write later than
    /// [`LONGEST_STALL`]. The file then has every record.
    #[test]
    fn each_wait_lasts_until_the_thread_comes_to_its_write() {
        for (child, records) in [(true, 1), (false, 1), (false, QUEUED_RECORDS + 10)] {
            let folder = folder("late");
            let log_file = Arc::new(opened(&folder, child));
            log_file.queue().unwrap();
            // The thread waits here, ahead of a call to the system.
            let ahead = lock(&log_file.output.file);
            let waiting = Arc::clone(&log_file);
            let waits = std::thread::spawn(move || {
                let gave_up = |_: &usize| take(&waiting, "late\n", || true);
                let gave_up = (0..records).filter(gave_up).count();
                assert!(close(&waiting));
                gave_up
            });
            std::thread::sleep(2 * LONGEST_STALL);
            assert!(!waits.is_finished());
            assert_eq!(gave_up_at(&log_file), usize::MAX, "no wait has given up");
            drop(ahead);
            let gave_up = waits.join().unwrap();
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            // A child's record stays in the queue where its wait gives up.
            let dropped = if child { 0 } else { gave_up };
            assert_eq!(written.lines().count(), records - dropped);
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// A record of a child, a record that finds the queue full and a close each
    /// give up while the system holds a write of the thread, and cost one wait in
    /// all. Once the write ends, a close writes each record that waited.
    #[test]
    fn a_wait_gives_up_while_the_system_holds_a_write() {
        for (child, records) in [(true, 500), (false, 1), (false, QUEUED_RECORDS + 10)] {
            let folder = folder("held");
            let gate = Arc::new(Mutex::new(()));
            let held = lock(&gate);
            let system = Arc::clone(&gate);
            let log_file = opened_with(&folder, child, move || drop(lock(&system)));
            log_file.queue().unwrap();
            let waiting = Arc::clone(&log_file);
            within(LONGEST_ABSENCE, move || {
                for _ in 0..records {
                    waiting.take(b"waited\n");
                }
                for _ in 0..1000 {
                    assert_eq!(waiting.close(), None);
                }
            });
            assert_eq!(gave_up_at(&log_file), 1, "inside the first write");
            drop(held);
            assert!(close(&log_file));
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            assert!(written.lines().all(|line| line == "waited"));
            assert!((records.min(QUEUED_RECORDS)..=records).contains(&written.lines().count()));
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// A record of a child, a record that finds the queue full and a close each
    /// wait for a write that lasts longer than [`LONGEST_STALL`] while its thread
    /// has a processor or waits for one. The file then has every record.
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    #[test]
    fn a_wait_does_not_count_the_time_in_which_a_write_has_or_wants_a_processor() {
        for (child, records) in [(true, 1), (false, 1), (false, QUEUED_RECORDS + 10)] {
            let folder = folder("computes");
            let (say, said) = channel();
            let mut first = Some(say);
            let output = Arc::new(OnceLock::<Arc<Output>>::new());
            let seen = Arc::clone(&output);
            let log_file = opened_with(&folder, child, move || {
                if let Some(say) = first.take() {
                    let began = Instant::now();
                    while began.elapsed() < 2 * LONGEST_STALL {
                        std::hint::spin_loop();
                    }
                    let output = seen.get().unwrap();
                    say.send(output.gave_up_at.load(Ordering::Relaxed)).unwrap();
                }
            });
            assert!(output.set(Arc::clone(&log_file.output)).is_ok());
            log_file.queue().unwrap();
            let gave_up = |_: &usize| take(&log_file, "computed\n", || true);
            let gave_up = (0..records).filter(gave_up).count();
            assert!(close(&log_file));
            let system = thread_state::said::take();
            assert_eq!(said.recv(), Ok(usize::MAX), "no wait gives up, {system:?}");
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            // A child's record stays in the queue where its wait gives up.
            let dropped = if child { 0 } else { gave_up };
            assert_eq!(written.lines().count(), records - dropped);
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// A wait for a write whose thread computes for good lasts for
    /// [`LONGEST_ABSENCE`] and gives up. Any number of later ones costs no other
    /// wait.
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    #[test]
    fn a_wait_ends_where_a_write_computes_for_good() {
        let folder = folder("computes-for-good");
        let goes_on = Arc::new(AtomicBool::new(true));
        let computes = Arc::clone(&goes_on);
        let log_file = opened_with(&folder, true, move || {
            while computes.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        });
        let waiting = Arc::clone(&log_file);
        let (waited, system) = within(10 * A_MINUTE, move || {
            let began = Instant::now();
            for _ in 0..QUEUED_IN_A_CHILD + 1000 {
                waiting.take(b"waited\n");
            }
            for _ in 0..1000 {
                assert_eq!(waiting.close(), None);
            }
            (began.elapsed(), thread_state::said::take())
        });
        assert!(waited >= LONGEST_ABSENCE, "{waited:?}, {system:?}");
        goes_on.store(false, Ordering::Relaxed);
        assert!(close(&log_file));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Its drop waits for the lock.
    struct Held(Arc<Mutex<()>>);

    impl Drop for Held {
        fn drop(&mut self) {
            drop(lock(&self.0));
        }
    }

    /// A close gives true while the system still ends the thread, as where that
    /// waits for a lock that the thread of this test holds.
    #[test]
    fn a_close_does_not_wait_for_the_system_to_end_the_thread() {
        thread_local! {
            static AT_THE_END: RefCell<Option<Held>> = const { RefCell::new(None) };
        }
        let folder = folder("ends");
        let gate = Arc::new(Mutex::new(()));
        let held = lock(&gate);
        let system = Arc::clone(&gate);
        let log_file = opened_with(&folder, false, move || {
            AT_THE_END.set(Some(Held(Arc::clone(&system))));
        });
        log_file.queue().unwrap();
        log_file.take(b"written\n");
        let closing = Arc::clone(&log_file);
        assert!(within_a_minute(move || close(&closing)));
        drop(held);
        assert_eq!(log_file.close(), Some(false));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A close gives up while the system holds the close of the file, and a later
    /// one gives true once the file is closed. In a child forked at that moment it
    /// gives false.
    #[test]
    fn a_close_gives_up_while_the_system_holds_the_close_of_the_file() {
        for forked in [false, true] {
            let folder = folder("held-close");
            let gate = Arc::new(Mutex::new(()));
            let held = lock(&gate);
            let system = Held(Arc::clone(&gate));
            let log_file = opened_with(&folder, false, move || {
                let _closes_with_the_file = &system;
            });
            log_file.queue().unwrap();
            log_file.take(b"written\n");
            let writing = Arc::clone(&log_file.output);
            within_a_minute(move || {
                while writing.calls.load(Ordering::Relaxed) < 2 {
                    std::thread::yield_now();
                }
            });
            let closing = Arc::clone(&log_file);
            within_a_minute(move || {
                for _ in 0..1000 {
                    assert_eq!(closing.close(), None);
                }
            });
            assert_eq!(gave_up_at(&log_file), 3, "after the one write");
            drop(held);
            if forked {
                // The thread lets this lock go once it has closed the file.
                drop(lock(&log_file.output.file));
                assert_eq!(log_file.hand_over().close(), Some(false));
            } else {
                assert!(close(&log_file));
            }
            assert_eq!(log_file.close(), Some(false));
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            assert_eq!(written, "written\n");
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// The thread goes on after a write that panics, as one does where the
    /// appender can neither make the next file nor say so on stderr, and the file
    /// has each record once.
    #[test]
    fn the_thread_goes_on_after_a_write_that_panics() {
        for child in [false, true] {
            let folder = folder("panics");
            let mut writes = 0;
            let log_file = opened_with(&folder, child, move || {
                writes += 1;
                if writes == 2 {
                    std::panic::resume_unwind(Box::new("the write panics"));
                }
            });
            log_file.queue().unwrap();
            for number in 0..10 {
                let last = format!("{number}\n");
                let written = || std::fs::read_to_string(folder.join("engine.log")).unwrap();
                take(&log_file, &last, || written().ends_with(&last));
            }
            assert!(close(&log_file));
            let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
            assert_eq!(written, "0\n1\n2\n3\n4\n5\n6\n7\n8\n9\n");
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// Where the thread never comes to a write, as after the system has ended
    /// it, a record of a child waits for [`LONGEST_ABSENCE`] and gives up. Any
    /// number of later records and closes costs no other wait, also where a
    /// thread that the system has ended was in a close.
    #[test]
    fn a_wait_ends_where_the_thread_never_comes_to_its_write() {
        let folder = folder("absent");
        let log_file = Arc::new(opened(&folder, true));
        log_file.queue().unwrap();
        let ahead = lock(&log_file.output.file);
        let in_a_close = lock(&log_file.thread);
        let waiting = Arc::clone(&log_file);
        let waited = within(10 * A_MINUTE, move || {
            let began = Instant::now();
            for _ in 0..QUEUED_IN_A_CHILD + 1000 {
                waiting.take(b"waited\n");
            }
            for _ in 0..1000 {
                assert_eq!(waiting.close(), None);
            }
            began.elapsed()
        });
        assert!(waited >= LONGEST_ABSENCE);
        drop((ahead, in_a_close));
        assert!(close(&log_file));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A record of a child and a close wait for nothing where the thread has
    /// panicked. A child whose thread does not start writes its record itself,
    /// and gives up where the system holds a write of another thread, also while
    /// one starts the thread.
    #[test]
    fn no_call_waits_for_a_thread_that_panicked_or_did_not_start() {
        let folder = folder("panicked");
        let log_file = opened(&folder, true);
        let (queue, queued) = sync_channel(QUEUED_IN_A_CHILD);
        let thread = std::thread::spawn(move || {
            let _first = queued.recv();
            std::panic::resume_unwind(Box::new("the thread panics"));
        });
        log_file.queue.set(queue).unwrap();
        *lock(&log_file.thread) = Some(thread);
        for _ in 0..QUEUED_IN_A_CHILD + 1000 {
            log_file.take(b"lost\n");
        }
        assert_eq!(log_file.close(), Some(true));
        assert_eq!(gave_up_at(&log_file), usize::MAX, "no wait has given up");

        let log_file = Arc::new(opened(&folder, true));
        // No thread starts after a close.
        log_file.closed.store(true, Ordering::Relaxed);
        log_file.take_in_child(b"written\n");
        assert_eq!(gave_up_at(&log_file), usize::MAX, "no wait has given up");
        let held = hold(&log_file.output);
        let waiting = Arc::clone(&log_file);
        within_a_minute(move || waiting.take_in_child(b"dropped\n"));
        drop(held);
        assert_eq!(log_file.close(), Some(true));
        let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
        assert_eq!(written, "written\n");

        let log_file = Arc::new(opened(&folder, true));
        let (held, starting) = (hold(&log_file.output), lock(&log_file.thread));
        let waiting = Arc::clone(&log_file);
        within_a_minute(move || waiting.take(b"dropped\n"));
        drop((held, starting));
        assert_eq!(log_file.close(), Some(true));
        let written = std::fs::read_to_string(folder.join("engine.log")).unwrap();
        assert_eq!(written, "written\n");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A wait lasts for as long as one write follows another, also for longer
    /// than [`LONGEST_STALL`]. A turn that takes long counts for a part of it, so
    /// a wait goes on after one in which the thread that waits had no processor.
    #[test]
    fn a_wait_counts_one_write_alone_and_no_long_turn() {
        let place = Place::new(Path::new("logs"), "engine.log", Rotation::NEVER);
        let output = LogFile::new(place, None, false).output;
        let (began, mut write) = (Instant::now(), None);
        let waited = output.wait_for(std::thread::sleep, || {
            drop(write.take());
            write = Some(hold(&output));
            (began.elapsed() >= 2 * LONGEST_STALL).then_some(())
        });
        assert!(waited.is_some());

        let mut turns = 0;
        let waited = output.wait_for(std::thread::sleep, || {
            turns += 1;
            if turns == 2 {
                std::thread::sleep(LONGEST_STALL);
            }
            (turns == 3).then_some(())
        });
        assert!(waited.is_some());
    }

    /// A child has each record in the file as the call returns, up to its own
    /// close, which ends its thread. The thread starts at the first record. The
    /// child writes through the file of its parent, or through one that its
    /// first record opens where a thread of the parent was inside a write at the
    /// fork, and counts no write of its parent. The hook of the fork hands the
    /// file over to a child that has the ID of its parent. A child of that child
    /// does the same.
    #[test]
    fn a_child_writes_each_record_at_once_up_to_its_own_close() {
        let this = Process::current();
        let other = this.another_with_the_same_id();
        for (inside_a_write, process) in
            [(false, other), (true, other), (false, this), (true, this)]
        {
            let folder = folder("child");
            let written = || std::fs::read_to_string(folder.join("engine.log")).unwrap();
            let parent = of(process, &folder);
            let held = inside_a_write.then(|| hold(&parent.output));
            let child = if process == this {
                parent.last().hand_over()
            } else {
                parent.own()
            };
            assert!(child.queue.get().is_none() && std::ptr::eq(child, parent.own()));
            assert_eq!(child.output.calls.load(Ordering::Relaxed), 0);
            take(child, "child\n", || written() == "child\n");
            assert_eq!(written(), "child\n");
            let held_by_child = inside_a_write.then(|| hold(&child.output));
            let grandchild = child.last().hand_over();
            assert!(grandchild.queue.get().is_none() && std::ptr::eq(grandchild, parent.own()));
            let both = "child\ngrandchild\n";
            take(grandchild, "grandchild\n", || written() == both);
            assert_eq!(written(), both);
            assert!(close(grandchild));
            assert_eq!(Arc::strong_count(&grandchild.output), 1, "its thread");
            assert_eq!(grandchild.close(), Some(false));
            grandchild.take(b"after the close\n");
            assert_eq!(written(), both);
            drop((held, held_by_child));
            for log_file in [child, &parent] {
                assert_eq!(close(log_file), inside_a_write, "each has its own file");
            }
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    /// The records of a child cost one wait in all where the file takes none, and
    /// so do its closes. Once the file takes records, the next record waits until
    /// the file has it, after those that waited. A record that comes after the
    /// end of the thread waits for nothing.
    #[test]
    fn a_child_waits_once_for_a_file_that_takes_no_record() {
        let folder = folder("stalled-child");
        let parent = Arc::new(of(Process::current(), &folder));
        let held_by_child = hold(&parent.hand_over().output);
        let child = Arc::clone(&parent);
        let waited = within_a_minute(move || {
            let began = Instant::now();
            for number in 0..QUEUED_IN_A_CHILD / 2 {
                child.own().take(format!("{number}\n").as_bytes());
            }
            began.elapsed()
        });
        assert!(waited >= LONGEST_STALL);
        drop(held_by_child);
        let child = parent.own();
        let written = || std::fs::read_to_string(folder.join("engine.log")).unwrap();
        take(child, "later\n", || written().ends_with("later\n"));
        let written = written();
        let mut lines: Vec<_> = (0..QUEUED_IN_A_CHILD / 2)
            .map(|number| number.to_string())
            .collect();
        lines.push("later".to_string());
        assert_eq!(written.lines().collect::<Vec<_>>(), lines);

        let held = hold(&child.output);
        let closing = Arc::clone(&parent);
        within_a_minute(move || {
            for _ in 0..QUEUED_IN_A_CHILD + 1000 {
                closing.own().take(b"waited\n");
            }
            for _ in 0..1000 {
                assert_eq!(closing.own().close(), None);
            }
        });
        drop(held);
        let closing = Arc::clone(&parent);
        assert!(within_a_minute(move || close(closing.own())));
        let before = gave_up_at(parent.own());
        parent.own().take_in_child(b"after the end\n");
        assert_eq!(gave_up_at(parent.own()), before, "no wait has given up");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A folder that is relative is one in the working folder of the setup, and
    /// a later change of the working folder does not move the log file.
    #[test]
    fn the_place_of_the_log_file_holds_the_working_folder_of_the_setup() {
        let place = Place::new(Path::new("logs"), "engine.log", Rotation::NEVER);
        assert_eq!(place.folder, std::env::current_dir().unwrap().join("logs"));
    }
}
