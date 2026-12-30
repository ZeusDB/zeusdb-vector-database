//! The process that the engine runs in.
//!
//! A child process that `fork()` makes starts with a copy of its parent's
//! memory, so a value in it can belong to the parent, or to a process that the
//! parent is a copy of. Such a value names its process with a [`Process`].

use std::sync::atomic::{AtomicU64, Ordering};

/// One process, told apart from every process that it is a copy of.
///
/// The system gives the ID of a process that ended to a later one, so two
/// processes can have one ID. They differ in the generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Process {
    id: u32,
    /// 1 in the first process, and one more in each child than in its parent.
    generation: u32,
}

/// The last process seen, its generation in the upper half and its ID in the
/// lower, or 0.
static SEEN: AtomicU64 = AtomicU64::new(0);

impl Process {
    /// The process that runs this code.
    pub fn current() -> Self {
        Self::of(&SEEN, std::process::id())
    }

    /// The process with the ID `id`, which must be the calling process, after
    /// the one that `seen` holds. Another ID is that of a child in which
    /// [`see_forked_child`] has not run.
    fn of(seen: &AtomicU64, id: u32) -> Self {
        let last = seen.load(Ordering::Relaxed);
        let process = Self::from_bits(last);
        if process.id == id {
            return process;
        }
        let child = process.child(id);
        match seen.compare_exchange(last, child.bits(), Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => child,
            // Another thread of this process was first.
            Err(first) => Self::from_bits(first),
        }
    }

    /// The child of this process that has the ID `id`.
    fn child(self, id: u32) -> Self {
        Self {
            id,
            generation: self.generation + 1,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "each half of the 64 bits holds one of the two fields"
    )]
    fn from_bits(bits: u64) -> Self {
        Self {
            id: bits as u32,
            generation: (bits >> 32) as u32,
        }
    }

    fn bits(self) -> u64 {
        u64::from(self.generation) << 32 | u64::from(self.id)
    }

    /// The ID that the system gave the process.
    pub(crate) fn id(self) -> u32 {
        self.id
    }

    /// Another process with the ID of this one.
    #[cfg(any(test, feature = "test-support"))]
    pub fn another_with_the_same_id(self) -> Self {
        Self {
            generation: self.generation + 2,
            ..self
        }
    }
}

/// See the process of a child just forked, while it has one thread. It is
/// another process than its parent, whatever ID the system gave it. The binding
/// calls this from `os.register_at_fork`.
pub fn see_forked_child() {
    see_child(&SEEN, std::process::id());
}

/// Put the child with the ID `id` in the place of its parent in `seen`.
fn see_child(seen: &AtomicU64, id: u32) {
    let parent = Process::from_bits(seen.load(Ordering::Relaxed));
    seen.store(parent.child(id).bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    /// A process is the same one at every call. A child is another one, and so
    /// is a child of the child that has the ID of the first.
    #[test]
    fn a_later_process_with_the_id_of_an_earlier_one_is_another_process() {
        let seen = AtomicU64::new(0);
        let first = Process::of(&seen, 7);
        assert_eq!(Process::of(&seen, 7), first);
        let child = Process::of(&seen, 8);
        assert_ne!(child, first);
        let later = Process::of(&seen, 7);
        assert_eq!(later.id(), first.id());
        assert_ne!(later, first);
        assert_eq!(Process::of(&seen, 7), later);
    }

    /// The hook that runs in a child sees another process, also where the
    /// system gave the child the ID of its parent.
    #[test]
    fn a_forked_child_with_the_id_of_its_parent_is_another_process() {
        let seen = AtomicU64::new(0);
        let parent = Process::of(&seen, 1);
        see_child(&seen, 1);
        let child = Process::of(&seen, 1);
        assert_eq!(child.id(), parent.id());
        assert_ne!(child, parent);
        assert_eq!(Process::of(&seen, 1), child);
    }

    /// Threads that ask for the first time at one moment all get one process.
    #[test]
    fn threads_that_ask_together_get_one_process() {
        let seen = AtomicU64::new(0);
        let together = Barrier::new(4);
        let given: Vec<Process> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        together.wait();
                        Process::of(&seen, 7)
                    })
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(
            given.iter().all(|process| *process == given[0]),
            "{given:?}"
        );
    }
}
