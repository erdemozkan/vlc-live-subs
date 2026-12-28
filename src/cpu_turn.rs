//! One turn at a time on the processor.
//!
//! The Windows and Linux downloads run both Whisper and NLLB on the processor, each with up to 4
//! threads. Side by side on a 4-thread PC they slow each other down several times over, and
//! subtitles come too late. Taking turns, each gets the whole processor and finishes sooner.

use std::sync::{Mutex, MutexGuard};

/// This build can run Whisper on a graphics card at all (the Windows and Linux downloads cannot).
pub const BUILT_WITH_GPU: bool =
    cfg!(any(target_os = "macos", feature = "vulkan", feature = "cuda"));

static TURN: Mutex<()> = Mutex::new(());

/// Wait for the processor and hold it until the guard is dropped. Call it on a blocking thread.
/// `None`, without waiting, in builds that run Whisper on a graphics card.
pub fn take() -> Option<MutexGuard<'static, ()>> {
    (!BUILT_WITH_GPU).then(lock)
}

fn lock() -> MutexGuard<'static, ()> {
    // The lock protects no data, so one that a panicking thread left behind is still good.
    TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_at_a_time_and_a_crash_does_not_block_the_next() {
        let held = lock();
        assert!(TURN.try_lock().is_err());
        drop(held);
        let _ = std::thread::spawn(|| {
            let _held = lock();
            panic!("expected in this test");
        })
        .join();
        drop(lock());
    }
}
