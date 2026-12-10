//! `LARP_SUBMIT_AHEAD` (on by default since the 1.3 playtest, `=0` off): the title's queue
//! calls are run by a thread of the layer's own (`larp-submit-ahead`), in the
//! order the title made them, and the title's `ExecuteCommandLists` returns
//! once its lists' host sides are taken.
//!
//! Why (read 8 Dec 2026, run PERF-GF-base2, `LARP_CARD_TIMES`): the title's
//! `ExecuteCommandLists` spent 8.3-9.4 ms a frame inside the layer, about 1 ms
//! a call, on the title's own thread, preparing each submission
//! (`Host::submit`: the steps, the fed heap's copies, textures, card copies,
//! the host's `ExecuteCommandLists`). The card's idle between lists was
//! 5.2-6.4 ms a frame, and most of it in about one stretch a frame before a
//! submission was sent: 2.6-3.7 ms before the title's call, 1.0-1.2 ms after
//! it while the layer prepared it. Time the layer spends on the title's thread
//! delays the title's next calls, so part of "before the title's call" is the
//! layer's too. Here the preparing runs beside the title's thread.
//!
//! What runs where:
//! - On the title's thread, at its call: what reads the title's lists (their
//!   host sides taken, as for a queue that holds a submission:
//!   `crate::list::detach`, `detach_parts` from the first list cut at a wait
//!   for a memory value; whether a list asked for the view pass; frame
//!   generation's note of an upscaler dispatch). The title may reset its
//!   lists once the call returns.
//! - On `larp-submit-ahead`, in the order of the title's calls on all
//!   queues: the rest of the submission as `crate::queue`'s `submit_cut` did
//!   it at the call (`crate::queue::Ahead::run`), and the title's queue
//!   `Signal`s and `Wait`s made while calls are still to run.
//!
//! Where the title's thread waits for every call made so far to have run
//! ([`drain`]): its present (the frame's work is behind it on the card, and
//! what queues hold is run there), the last release of a queue, a queue's
//! suspend, a blocking wait on a fence with no event (it settles the flights),
//! and a submission on no queue. Nothing else of the title's sees a call run
//! later: fences are set when the flights land, after the thread sent them,
//! so a title that waits for its fence (by event or by reading its memory)
//! waits for this thread too; the thread waits for nothing the title does.
//!
//! What it changes: what the preparing reads of title memory and of the
//! title's heap is read a little later than the call (still before the
//! flight's fence is set): writes the title makes after its call to memory
//! its submitted lists read, without waiting for them, may be seen by them.
//! That is a race on the console too (the card reads title memory when it
//! runs); the layer already accepts it for flights (`crate::host::late`).
//!
//! `LARP_SUBMIT_AHEAD_MERGE=1` (off; only with the above): calls on one queue
//! still waiting for the thread, one right behind the other with nothing
//! between (no signal, wait or other queue's call), none with a list cut at a
//! wait, go to the host as one submission (at most 64 title lists): one
//! preparing, one flight, one wait for the copy queue, as if the title had
//! made one call. Inside one submission a later list's steps may change what
//! an earlier list sees (`crate::host::sendprep`), as within one call today.
//!
//! Not with `LARP_GPU_TIMING` (no flights) or `LARP_SEND_AS_PREPARED=1` (it
//! reads the title's lists while it sends): then off, said once.
//!
//! A line every 5 s with the frame line ([`line`]).

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// The most calls waiting for the thread: past it the title's call waits
/// for one to run (counted).
const MOST_QUEUED: usize = 64;

/// The most title lists a merged submission holds (`LARP_SUBMIT_AHEAD_MERGE`).
const MOST_MERGED_LISTS: usize = 64;

/// Whether an opt-in switch's value is on: `1`, `on`, `true`.
fn opted(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// Whether the title's queue calls run on the layer's thread (`LARP_SUBMIT_AHEAD`, on by default
/// since the 1.3 playtest: a laptop CPU spent 10-20 ms a frame preparing submissions; `=0` turns it off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("LARP_SUBMIT_AHEAD").is_ok_and(|v| {
            let v = v.trim();
            v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
        }) {
            return false;
        }
        if !crate::host::late() {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): needs flights, and LARP_GPU_TIMING is set; off");
            return false;
        }
        if std::env::var("LARP_SEND_AS_PREPARED").is_ok_and(|v| v.trim() == "1") {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): not with LARP_SEND_AS_PREPARED=1; off");
            return false;
        }
        tracing::info!(
            merge = merge(),
            "submit ahead (LARP_SUBMIT_AHEAD): the title's queue calls run in their order on the thread \
             larp-submit-ahead; its ExecuteCommandLists returns once the lists' host sides are taken"
        );
        true
    })
}

/// `LARP_SUBMIT_AHEAD_MERGE=1`: calls right behind each other on one queue go as one.
fn merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opted("LARP_SUBMIT_AHEAD_MERGE"))
}

/// A call for the thread.
enum Work {
    /// A title submission.
    Lists(crate::queue::Ahead),
    /// A queue's `Signal` or `Wait`.
    Call(Box<dyn FnOnce() + Send>),
}

/// The calls waiting for the thread, with when each was made; calls given
/// and calls run, since the start.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line { queue: VecDeque::new(), pushed: 0, done: 0 });
/// Told when a call joins [`LINE`] (the thread waits on it).
static GIVEN: Condvar = Condvar::new();
/// Told when calls have run (drains and a full line wait on it).
static RAN: Condvar = Condvar::new();
/// [`Line::pushed`] and [`Line::done`], for [`busy`] without the lock (set under it).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread is `larp-submit-ahead`.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether calls given to the thread have not all run: a queue's `Signal` or
/// `Wait` made now goes behind them. False with the switch off.
pub(crate) fn busy() -> bool {
    on() && PUSHED.load(SeqCst) != DONE.load(SeqCst)
}

/// Where the title's thread waits for the calls made so far ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// The counts since the last line.
const CALLS: usize = 0;
const LISTS: usize = 1;
const MERGED: usize = 2;
const OTHER: usize = 3;
const TAKE_US: usize = 4;
const RUN_US: usize = 5;
const DELAY_US: usize = 6;
const DELAY_MOST_US: usize = 7;
const QUEUED_MOST: usize = 8;
const FULL: usize = 9;
const FULL_US: usize = 10;
/// Runs of the thread (a merged submission is one).
const RUNS: usize = 11;
/// Drains that waited, and their microseconds, by [`Drain`] (2 each).
const DRAINS: usize = 12;
/// Runs begun more than [`LATE_US`] after their call was made.
const LATE: usize = DRAINS + 8;
const N: usize = LATE + 1;

/// A run begun this long after its call (8 ms, half a frame at 60) is counted late ([`LATE`]):
/// what it reads of title memory is read that much after the title's call.
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Starts the thread, once; false if there is none (the calls then run on
/// the title's thread).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): no thread; the title's calls run on its own");
            false
        }
    })
}

/// Gives the thread a call, behind those given before.
fn push(work: Work) {
    if !started() {
        run(work);
        return;
    }
    let mut line = lock();
    if line.queue.len() >= MOST_QUEUED {
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        add(FULL, 1);
        add(FULL_US, began.elapsed().as_micros() as u64);
    }
    line.queue.push_back((work, Instant::now()));
    line.pushed += 1;
    PUSHED.store(line.pushed, SeqCst);
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
}

/// A title submission whose lists' host sides were taken (from `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, began: Instant) {
    add(CALLS, 1);
    add(LISTS, ahead.lists() as u64);
    push(Work::Lists(ahead));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// A queue's `Signal` or `Wait` behind the calls not run yet ([`busy`]).
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    add(OTHER, 1);
    push(Work::Call(Box::new(call)));
}

/// Waits until every call given to the thread before this one has run.
/// Nothing on the thread itself, and nothing with the switch off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

/// [`drain`] past its checks.
fn wait_all(why: Drain) {
    let began = Instant::now();
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(),
        Work::Call(call) => call(),
    }
}

/// `larp-submit-ahead`: runs the calls in the order they were given.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // Where the title's submit thread stood (the title runs its render threads at the
    // highest): it mostly waits, and each run is one the card may stand idle for.
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    loop {
        let (mut work, at, mut taken) = {
            let mut line = lock();
            while line.queue.is_empty() {
                line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            let Some((work, at)) = line.queue.pop_front() else { continue };
            (work, at, 1u64)
            // (the lock goes here; merging takes it again)
        };
        if merge()
            && let Work::Lists(first) = &mut work
        {
            let mut line = lock();
            while matches!(line.queue.front(), Some((Work::Lists(_), _))) {
                let Some((Work::Lists(next), next_at)) = line.queue.pop_front() else { break };
                match first.absorb(next, MOST_MERGED_LISTS) {
                    Ok(()) => {
                        taken += 1;
                        add(MERGED, 1);
                    }
                    Err(back) => {
                        line.queue.push_front((Work::Lists(back), next_at));
                        break;
                    }
                }
            }
        }
        let delay = at.elapsed().as_micros() as u64;
        add(RUNS, 1);
        add(DELAY_US, delay);
        STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
        if delay > LATE_US {
            add(LATE, 1);
        }
        let began = Instant::now();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work))).is_err() {
            // As on the title's thread, where it could not unwind out of the call.
            tracing::error!("submit ahead (LARP_SUBMIT_AHEAD): a title's queue call failed on larp-submit-ahead; ending");
            std::process::abort();
        }
        add(RUN_US, began.elapsed().as_micros() as u64);
        {
            let mut line = lock();
            line.done += taken;
            DONE.store(line.done, SeqCst);
        }
        RAN.notify_all();
    }
}

/// With the frame line: over `frames` frames since the last.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| (per(s[DRAINS + 2 * d as usize]), ms(s[DRAINS + 2 * d as usize + 1]));
    let (present, fence, release, other) = (drain(Drain::Present), drain(Drain::Fence), drain(Drain::Release), drain(Drain::Other));
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD{}), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists, {:.1} \
         merged into the one before) and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking \
         the lists, {:.3} ms waiting for the calls to have run at the present ({:.1}), {:.3} at a fence ({:.1}), {:.3} \
         at a queue's release ({:.1}), {:.3} elsewhere ({:.1}), {:.3} for room in a full line ({:.1}); on \
         larp-submit-ahead {:.3} ms running them, a call begun {:.3} ms after it was made on average and {:.3} at \
         most, {} runs begun over 8 ms after their call; at most {} calls waiting",
        if merge() { ", _MERGE" } else { "" },
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[MERGED]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
    );
}

#[cfg(test)]
mod tests {
    use super::{Drain, Work, push, wait_all};
    use std::sync::{Arc, Mutex};

    /// Calls run in the order given, past a full line, and a drain returns once all have.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..200u32 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..200).collect::<Vec<_>>());
    }
}