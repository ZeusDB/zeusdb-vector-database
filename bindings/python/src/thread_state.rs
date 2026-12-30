//! Whether a thread of this process has a processor or waits for one. Windows,
//! Linux and macOS tell it for each thread. On other systems the answer here is
//! always no.

use crate::interpreter;
use pyo3::prelude::*;

#[cfg(target_os = "linux")]
use linux as system;
#[cfg(target_os = "macos")]
use macos as system;
#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
use other as system;
#[cfg(windows)]
use windows as system;

/// The ID of a thread, as the system gives it.
#[cfg(not(target_os = "macos"))]
pub(crate) type Id = u32;
#[cfg(target_os = "macos")]
pub(crate) type Id = u64;

/// An [`Id`] that threads share.
#[cfg(not(target_os = "macos"))]
pub(crate) type AtomicId = std::sync::atomic::AtomicU32;
#[cfg(target_os = "macos")]
pub(crate) type AtomicId = std::sync::atomic::AtomicU64;

#[cfg(target_os = "macos")]
pub(crate) use macos::find_function;

/// The ID of the calling thread, for [`is_scheduled`].
pub(crate) fn current() -> Id {
    system::current()
}

/// Whether `thread` of this process has a processor or waits for one.
///
/// It is false where the thread waits for anything else, where there is no such
/// thread, and where the system does not say.
pub(crate) fn is_scheduled(thread: Id) -> bool {
    let scheduled = system::is_scheduled(thread);
    #[cfg(test)]
    said::note(thread, scheduled);
    scheduled
}

/// [`is_scheduled`], with the interpreter released.
#[pyfunction(name = "_is_scheduled")]
pub fn is_scheduled_py(py: Python<'_>, thread: u64) -> bool {
    interpreter::release(py, || Id::try_from(thread).is_ok_and(is_scheduled))
}

/// What the system said to the calling thread, for the message of a test.
#[cfg(test)]
pub(crate) mod said {
    use super::{system, Id};
    use std::cell::RefCell;

    thread_local! {
        static SAID: RefCell<Vec<(String, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// The most answers that differ from the one before them.
    const MOST: usize = 100;

    /// Keep the answer on `thread`, and what the system says of it at once after
    /// that.
    pub(super) fn note(thread: Id, scheduled: bool) {
        let answer = format!("{thread} {scheduled} {}", system::answer(thread));
        SAID.with_borrow_mut(|said| match said.last_mut() {
            Some((last, times)) if *last == answer => *times += 1,
            _ => {
                if said.len() == MOST {
                    said.remove(0);
                }
                said.push((answer, 1));
            }
        });
    }

    /// The last answers since the last call of this, each with how many times it
    /// came in a row.
    pub(crate) fn take() -> Vec<(String, usize)> {
        SAID.take()
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod other {
    pub(super) fn current() -> u32 {
        0
    }

    pub(super) fn is_scheduled(_thread: u32) -> bool {
        false
    }

    #[cfg(test)]
    pub(super) fn answer(_thread: u32) -> String {
        "nothing".to_string()
    }
}

#[cfg(target_os = "linux")]
mod linux {
    pub(super) fn current() -> u32 {
        // The link names the folder of the thread, which has its ID as its name.
        std::fs::read_link("/proc/thread-self")
            .ok()
            .and_then(|folder| folder.file_name()?.to_str()?.parse().ok())
            .unwrap_or(0)
    }

    pub(super) fn is_scheduled(thread: u32) -> bool {
        std::fs::read(format!("/proc/self/task/{thread}/stat")).is_ok_and(|stat| {
            // The name of the thread is in brackets, and can hold a bracket
            // itself. The state comes after the last one. It is R for a thread
            // that has a processor and for one that waits for one.
            let name_ends = stat.iter().rposition(|byte| *byte == b')');
            name_ends.and_then(|at| stat.get(at + 2)) == Some(&b'R')
        })
    }

    #[cfg(test)]
    pub(super) fn answer(thread: u32) -> String {
        match std::fs::read_to_string(format!("/proc/self/task/{thread}/stat")) {
            Ok(stat) => stat.rsplit(") ").flat_map(str::chars).take(1).collect(),
            Err(error) => error.to_string(),
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::io;
    use std::mem::{size_of, transmute};
    use std::sync::OnceLock;

    /// `PROC_PIDTHREADID64INFO`, which has `proc_pidinfo` give the thread of an
    /// ID.
    const THREAD_OF_AN_ID: c_int = 15;

    /// `TH_STATE_RUNNING`, the state of a thread that has a processor or waits
    /// for one.
    const RUNNING: i32 = 1;

    /// `struct proc_threadinfo`.
    #[repr(C)]
    #[derive(Default)]
    struct ThreadEntry {
        _times: [u64; 2],
        _usage_and_policy: [i32; 2],
        state: i32,
        _flags_and_sleep_time: [i32; 2],
        _priorities: [i32; 3],
        _name: [u64; 8],
    }

    /// `proc_pidinfo`, which takes a process, the kind of a question, an ID, and a
    /// buffer with its size.
    type Function = unsafe extern "C" fn(c_int, c_int, u64, *mut c_void, c_int) -> c_int;

    /// The function, or none where this macOS has none of its name.
    static FUNCTION: OnceLock<Option<Function>> = OnceLock::new();

    /// `RTLD_DEFAULT`, which has `dlsym` look in every library of the process.
    const EVERY_LIBRARY: *mut c_void = std::ptr::without_provenance_mut(usize::MAX - 1);

    extern "C" {
        fn pthread_threadid_np(thread: *const c_void, id: *mut u64) -> c_int;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Find the function that gives the state of a thread. The import does this
    /// once, and a forked child has what it found.
    pub(crate) fn find_function() -> Option<Function> {
        *FUNCTION.get_or_init(|| function_named(c"proc_pidinfo"))
    }

    fn function_named(name: &CStr) -> Option<Function> {
        // SAFETY: the name ends with a null byte. It is that of `proc_pidinfo`,
        // which the header of the system declares as [`Function`], or one that no
        // library has. A null pointer is none.
        unsafe { transmute::<*mut c_void, Option<Function>>(dlsym(EVERY_LIBRARY, name.as_ptr())) }
    }

    pub(super) fn current() -> u64 {
        let mut id = 0;
        // SAFETY: any thread can ask for its own ID at any time, which it does
        // with no thread named.
        unsafe { pthread_threadid_np(std::ptr::null(), &mut id) };
        id
    }

    pub(super) fn is_scheduled(thread: u64) -> bool {
        state(find_function(), thread).is_ok_and(|state| state == RUNNING)
    }

    /// The state of `thread` of this process, as `function` gives it.
    ///
    /// The question is one call to the system, which names the process and the
    /// thread by their IDs. A forked child has IDs of its own, and needs nothing
    /// else for it.
    fn state(function: Option<Function>, thread: u64) -> io::Result<i32> {
        let function = function.ok_or(io::ErrorKind::Unsupported)?;
        let mut entry = ThreadEntry::default();
        let process = std::process::id().cast_signed();
        let size = c_int::try_from(size_of::<ThreadEntry>()).map_err(io::Error::other)?;
        // SAFETY: the entry has `size` bytes, and any bytes are a value of each
        // number in it.
        let given = unsafe {
            let entry = (&raw mut entry).cast();
            function(process, THREAD_OF_AN_ID, thread, entry, size)
        };
        if given == size {
            Ok(entry.state)
        } else {
            Err(io::Error::last_os_error())
        }
    }

    #[cfg(test)]
    pub(super) fn answer(thread: u64) -> String {
        format!("{:?}", state(find_function(), thread))
    }

    /// A function that the system does not have gives no answer.
    #[cfg(test)]
    #[test]
    fn a_function_that_the_system_does_not_have_gives_no_answer() {
        assert!(function_named(c"zeusdb_no_such_function").is_none());
        assert!(state(None, current()).is_err());
        assert_eq!(state(find_function(), current()).unwrap(), RUNNING);
    }
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::mem::size_of;

    /// The class of `NtQuerySystemInformation` that gives each process with its
    /// threads.
    const PROCESSES: u32 = 5;

    /// What `NtQuerySystemInformation` gives where the buffer is too small.
    const TOO_SMALL: i32 = 0xC000_0004_u32 as i32;

    /// The words of the first buffer, which are 1 MiB, and of the largest one.
    const WORDS: usize = 1 << 17;
    const MOST_WORDS: usize = WORDS << 6;

    /// The states of a thread that has a processor or waits for one, being
    /// ready, running, standby and deferred ready.
    const SCHEDULED: [u32; 4] = [1, 2, 3, 7];

    /// `SYSTEM_PROCESS_INFORMATION`. Its threads stand after it.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcessEntry {
        /// The bytes from this entry to the next, or 0 in the last one.
        next: u32,
        threads: u32,
        _times: [i64; 6],
        _name: [usize; 2],
        _priority: i32,
        process: usize,
        _parent: usize,
        _handles_and_session: [u32; 2],
        _memory: [usize; 13],
        _transfers: [i64; 6],
    }

    /// `SYSTEM_THREAD_INFORMATION`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ThreadEntry {
        _times: [i64; 3],
        _wait_time: u32,
        _start: usize,
        _process: usize,
        thread: usize,
        _priorities: [i32; 2],
        _switches: u32,
        state: u32,
        _wait_reason: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            buffer: *mut c_void,
            size: u32,
            needed: *mut u32,
        ) -> i32;
    }

    pub(super) fn current() -> u32 {
        // SAFETY: any thread can ask for its own ID at any time.
        unsafe { GetCurrentThreadId() }
    }

    pub(super) fn is_scheduled(thread: u32) -> bool {
        processes()
            .and_then(|all| state(&all, thread))
            .is_some_and(|state| SCHEDULED.contains(&state))
    }

    /// Each process of the system with its threads, as the system gives them.
    fn processes() -> Option<Vec<u64>> {
        let mut words = WORDS;
        while words <= MOST_WORDS {
            let mut buffer = Vec::new();
            buffer.try_reserve_exact(words).ok()?;
            buffer.resize(words, 0_u64);
            let size = u32::try_from(words * size_of::<u64>()).ok()?;
            let mut needed = 0;
            // SAFETY: the buffer has `size` bytes, and its words have the
            // alignment that the entries ask for.
            let code = unsafe {
                NtQuerySystemInformation(PROCESSES, buffer.as_mut_ptr().cast(), size, &mut needed)
            };
            match code {
                0 => return Some(buffer),
                TOO_SMALL => words *= 2,
                _ => return None,
            }
        }
        None
    }

    #[cfg(test)]
    pub(super) fn answer(thread: u32) -> String {
        format!("{:?}", processes().and_then(|all| state(&all, thread)))
    }

    /// The state of `thread` of this process in `all`.
    fn state(all: &[u64], thread: u32) -> Option<u32> {
        let mut at = 0;
        loop {
            let process: ProcessEntry = read(all, at)?;
            if process.process == std::process::id() as usize {
                let first = at + size_of::<ProcessEntry>();
                return (0..process.threads as usize)
                    .map_while(|number| read(all, first + number * size_of::<ThreadEntry>()))
                    .find(|entry: &ThreadEntry| entry.thread == thread as usize)
                    .map(|entry| entry.state);
            }
            at += match process.next {
                0 => return None,
                next => next as usize,
            };
        }
    }

    /// The entry that starts at the byte `at` of `all`, or none where it would
    /// end past it.
    fn read<T: Copy>(all: &[u64], at: usize) -> Option<T> {
        if at.checked_add(size_of::<T>())? > size_of_val(all) {
            return None;
        }
        // SAFETY: the bytes are inside `all`, and each entry here holds numbers
        // alone, for which any bytes are a value.
        Some(unsafe {
            all.as_ptr()
                .cast::<u8>()
                .add(at)
                .cast::<T>()
                .read_unaligned()
        })
    }
}

#[cfg(all(test, any(windows, target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;
    use std::time::{Duration, Instant};

    const A_MINUTE: Duration = Duration::from_secs(60);

    /// A thread that computes is scheduled, also beside more such threads
    /// than there are processors, where most of them wait for one.
    #[test]
    fn a_thread_that_computes_is_scheduled_with_and_without_a_processor() {
        assert!(is_scheduled(current()), "{:?}", said::take());

        let threads = 4 * std::thread::available_parallelism().unwrap().get();
        let compute = AtomicBool::new(true);
        // Each thread gives its ID without a wait.
        let ids: Vec<_> = (0..threads).map(|_| AtomicId::new(0)).collect();
        let scheduled = std::thread::scope(|scope| {
            for id in &ids {
                let compute = &compute;
                scope.spawn(move || {
                    let began = Instant::now();
                    id.store(current(), Ordering::Relaxed);
                    while compute.load(Ordering::Relaxed) && began.elapsed() < 10 * A_MINUTE {
                        std::hint::spin_loop();
                    }
                });
            }
            let began = Instant::now();
            let id_of = |id: &AtomicId| id.load(Ordering::Relaxed);
            while ids.iter().any(|id| id_of(id) == 0) && began.elapsed() < A_MINUTE {
                std::thread::yield_now();
            }
            let scheduled = ids.iter().filter(|id| is_scheduled(id_of(id))).count();
            compute.store(false, Ordering::Relaxed);
            scheduled
        });
        let said = said::take();
        assert!(
            scheduled > threads * 3 / 4,
            "{scheduled} of {threads}, {said:?}"
        );
    }

    /// Wait until `thread` is not scheduled.
    fn until_not_scheduled(thread: Id) {
        let began = Instant::now();
        while is_scheduled(thread) {
            assert!(began.elapsed() < A_MINUTE, "{:?}", said::take());
            std::thread::yield_now();
        }
    }

    /// A thread that waits for a message is not scheduled, and neither is one
    /// that has ended or one that does not exist.
    #[test]
    fn a_thread_that_waits_is_not_scheduled() {
        let (to_it, messages) = channel::<()>();
        let (ids, its_id) = channel();
        let thread = std::thread::spawn(move || {
            ids.send(current()).unwrap();
            let _ = messages.recv();
        });
        let waits = its_id.recv().unwrap();
        until_not_scheduled(waits);
        drop(to_it);
        thread.join().unwrap();
        until_not_scheduled(waits);
        assert!(!is_scheduled(Id::MAX), "{:?}", said::take());
    }

    /// The system answers a thread that asks, forks, and asks again in the child
    /// and in a child of that child. Each process has a thread that computes and
    /// one whose write the system holds, and no thread of the process before it.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn a_thread_gets_the_answers_before_a_fork_and_in_each_child() {
        const NAME: &str =
            "thread_state::tests::a_thread_gets_the_answers_before_a_fork_and_in_each_child";
        const ALONE: &str = "ZEUSDB_TEST_FORK_ALONE";
        if std::env::var_os(ALONE).is_some() {
            fork::ask_and_fork(2, &[]);
            return;
        }
        // The test runs in a process of its own, which has no thread of another
        // test.
        let alone = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .unwrap();
        let said = [alone.stdout, alone.stderr].concat();
        let said = String::from_utf8_lossy(&said);
        assert!(
            alone.status.success() && said.contains("1 passed"),
            "{}\n{said}",
            alone.status
        );
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mod fork {
        use super::*;
        use std::ffi::{c_int, c_uint};
        use std::io::{pipe, Write};
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        extern "C" {
            fn fork() -> c_int;
            fn alarm(seconds: c_uint) -> c_uint;
            fn waitpid(child: c_int, status: *mut c_int, options: c_int) -> c_int;
            fn _exit(code: c_int) -> !;
        }

        /// How many times a thread asks for each answer.
        const TIMES: usize = 100;

        /// Ask in this process, and then in `children` generations of children,
        /// each forked by the calling thread. `before` are the threads of the
        /// process before this one. Each process says its steps on stderr, and an
        /// alarm ends one that waits for good, the last child first.
        pub(super) fn ask_and_fork(children: c_uint, before: &[Id]) {
            // SAFETY: a process can set its alarm at any time.
            unsafe { alarm(300 * (children + 1)) };
            eprintln!("start two threads, {children} children to come");
            let turns = Arc::new(AtomicUsize::new(0));
            let turn = Arc::clone(&turns);
            let computes = start(move || loop {
                turn.fetch_add(1, Ordering::Relaxed);
            });
            while turns.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
            // Nobody reads the pipe, so the system holds a write to it once it is
            // full.
            let (_unread, mut full) = pipe().unwrap();
            let held = start(move || while full.write_all(&[0; 4096]).is_ok() {});

            eprintln!("ask");
            let began = Instant::now();
            let mut in_a_row = 0;
            while in_a_row < TIMES {
                in_a_row = if is_scheduled(held) { 0 } else { in_a_row + 1 };
                assert!(began.elapsed() < A_MINUTE, "held, {:?}", said::take());
            }
            said::take();
            for _ in 0..TIMES {
                assert!(is_scheduled(current()), "asks, {:?}", said::take());
                assert!(is_scheduled(computes), "computes, {:?}", said::take());
            }
            for thread in before {
                assert!(!is_scheduled(*thread), "of before, {:?}", said::take());
            }
            if children > 0 {
                eprintln!("fork");
                fork_and_wait(|| ask_and_fork(children - 1, &[computes, held]));
            }
        }

        /// Start a thread that does `work`, and give its ID. The calling thread
        /// does not park for it. A child does not have what its parent parked
        /// with.
        fn start(work: impl FnOnce() + Send + 'static) -> Id {
            let id = Arc::new(AtomicId::new(0));
            let its_id = Arc::clone(&id);
            std::thread::spawn(move || {
                its_id.store(current(), Ordering::Relaxed);
                work();
            });
            let began = Instant::now();
            loop {
                match id.load(Ordering::Relaxed) {
                    0 => assert!(began.elapsed() < A_MINUTE, "a thread has no ID"),
                    id => return id,
                }
                std::thread::yield_now();
            }
        }

        /// Do `work` in a child that the calling thread forks, and wait for its
        /// end.
        fn fork_and_wait(work: impl FnOnce()) {
            // SAFETY: the child does `work` and ends, and no other thread of this
            // process holds a lock.
            let child = unsafe { fork() };
            assert!(child >= 0, "{}", std::io::Error::last_os_error());
            if child == 0 {
                let done = catch_unwind(AssertUnwindSafe(work));
                // SAFETY: the process ends here, and its threads end with it.
                unsafe { _exit(done.is_err().into()) }
            }
            let mut status = 0;
            // SAFETY: the process waits once for a child of its own.
            let ended = unsafe { waitpid(child, &mut status, 0) };
            assert_eq!(ended, child, "{}", std::io::Error::last_os_error());
            assert!(status == 0, "a child ended with the status {status:#x}");
        }
    }
}
