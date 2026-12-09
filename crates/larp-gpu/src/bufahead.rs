//! `LARP_BUFFER_AHEAD=report|1` (on by default, `0`/`off` disables it).
//! Buffer copies use the existing lookup and upload paths.
//!
//! A buffer's host copy is made at its first fetch (`crate::shadow::find` /
//! `found`): flight Z13 measured that fetch up to 199 ms inside a draw's
//! making on a recording thread. The title writes the buffer view's record
//! before it draws with it, and that write's making leaves buffer views for
//! later (`descriptor::host` `make_from`, `By::Write`). Here:
//!
//! - `report`: each such write's buffer range is noted (the first time it is
//!   seen, again after [`REHAND_MS`]), counted as "would be handed over";
//!   each draw-time fetch of 1 ms+ is looked up: the lead from the range's
//!   write to the fetch, as a distribution, and whether an ahead make would
//!   have covered it (a lead of `LARP_BUFFER_AHEAD_LEAD_MS`, default 5 ms).
//! - `1`: as report, and the range is handed to one worker thread
//!   (`larp-bufahead`, below normal priority) that calls `crate::shadow::find`
//!   for it, so the copy is made and stored exactly as a draw's fetch would
//!   make it; the draw then finds it. Bounds: per frame at most
//!   `LARP_BUFFER_AHEAD_FRAME_MB` (default 32) and `LARP_BUFFER_AHEAD_FRAME_N`
//!   (default 32) copies made; while copies made ahead and not yet drawn
//!   exceed `LARP_BUFFER_AHEAD_IDLE_MB` (default 128), nothing more is made
//!   (they age out of the account after [`AGE_FRAMES`] frames as "never
//!   drawn"; the copies themselves are let go by the copy table's own rules,
//!   as any copy).
//!
//! Counters (line every 5 s and at exit): handed over, queue drops, made
//! ahead (n, MB, ms) / found made already / no copy; skipped for the frame
//! cap and the idle cap; made ahead and used by a draw; never drawn (aged,
//! or let go); draw fetches of 1 ms+ despite a hand-over and why (not
//! finished: still queued or being made; skipped for a cap; another range;
//! the draw found another copy). Must be zero: a worker make with a view
//! lock held; the draw found another copy than the one made ahead for its
//! range while that one is alive.
//!
//! Not done: a byte compare of the copy made ahead with a draw-time one. A
//! copy's bytes are brought up to date from title memory by the same paths
//! (first upload, close uploads, write watch refresh ahead of each
//! submission) whoever made it; at a fetch the two would be compared at two
//! different times. The identity check above is what can differ.
//! Not done: buffer objects queued at their creation (every object would get
//! a copy whether drawn or not; the record write is the narrower signal).

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use crate::shadow::Shadow;

/// 0 off, 1 report, 2 on by default (read once).
fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("LARP_BUFFER_AHEAD").unwrap_or_default();
        let m = match v.trim() {
            "0" | "off" => 0,
            "report" => 1,
            // Flight F1-stall-bus-alias (cnf-extras):
            // the 1 ms+ fetches are the copy's creation (99.3 % of their time,
            // 91 % off the processor), and the lead from the view write to the
            // draw is 5 ms+ for 98.9 % of them: made real.
            "" | "1" | "on" => 2,
            other => {
                tracing::warn!(value = other, "LARP_BUFFER_AHEAD: report or 1; anything else is off");
                0
            }
        };
        if m != 0 {
            tracing::info!(
                "LARP_BUFFER_AHEAD={}: buffer ranges of the title's view writes noted{}; lead to draw-time fetches of \
                 1 ms+ measured (lead {} ms counts as covered); a line every 5 s and at exit",
                if m == 2 { "1" } else { "report" },
                if m == 2 {
                    format!(
                        " and their host copies made by a worker ahead of the draw (per frame at most {} MB / {} \
                         copies; none while {} MB made ahead are not drawn yet)",
                        frame_mb(),
                        frame_n(),
                        idle_mb()
                    )
                } else {
                    String::new()
                },
                lead_ms()
            );
            unsafe extern "C" {
                fn atexit(f: extern "C" fn()) -> i32;
            }
            extern "C" fn at_exit() {
                line(true);
            }
            // SAFETY: the callback has static lifetime and takes no arguments.
            unsafe { atexit(at_exit) };
            let _ = std::thread::Builder::new().name("larp-bufahead-report".into()).spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(5));
                    line(false);
                }
            });
        }
        m
    })
}

/// Any value.
#[inline]
pub(crate) fn on() -> bool {
    mode() != 0
}

fn env_u64(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}
fn lead_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_LEAD_MS", 5))
}
fn frame_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_MB", 32))
}
fn frame_n() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_N", 32))
}
fn idle_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_IDLE_MB", 128))
}

/// A range seen again after this long is handed over again (its copy may
/// have been let go, or the memory given to another buffer).
const REHAND_MS: u64 = 2_000;
/// Ranges noted at most (the note is cleared when over: counted).
const MOST_NOTED: usize = 32_768;
/// Hand-overs queued at most (more are dropped: counted).
const MOST_QUEUED: usize = 4_096;
/// A copy made ahead and not drawn this many frames is counted never drawn.
const AGE_FRAMES: u64 = 300;

// ---------------------------------------------------------------- counters

#[derive(Clone, Copy)]
enum C {
    Handed,
    HandedMb,
    QueueDrops,
    NotedCleared,
    Made,
    MadeBytes,
    MadeNs,
    FoundMade,
    FoundNs,
    NoCopy,
    SkipFrame,
    SkipIdle,
    Used,
    NeverAged,
    NeverLetGo,
    SlowFetch,
    SlowFetchNs,
    Covered,
    SlowNotFinished,
    SlowSkipped,
    SlowOtherRange,
    SlowOtherCopy,
    SlowNotHanded,
    /// Must be zero.
    OtherCopyAlive,
}
const N: usize = C::OtherCopyAlive as usize + 1;
static CN: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Lead of draw fetches of 1 ms+: none noted, under 1, 1-5, 5-20, 20-100, 100+ ms.
static LEAD: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static MADE_LONGEST: AtomicU64 = AtomicU64::new(0);

#[inline]
fn add(c: C, n: u64) {
    CN[c as usize].fetch_add(n, Relaxed);
    CT[c as usize].fetch_add(n, Relaxed);
}

// ---------------------------------------------------------------- the notes

/// What became of a noted range.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Noted (report), or queued (`1`).
    Queued,
    Making,
    /// Made by the worker (the copy's address), or found made.
    Made(usize),
    Found(usize),
    NoCopy,
    Skipped,
}

struct Note {
    end: u64,
    first: Instant,
    state: State,
}

static NOTED: Mutex<BTreeMap<u64, Note>> = Mutex::new(BTreeMap::new());

/// A copy made ahead, until drawn or aged.
struct Ahead {
    copy: Weak<Shadow>,
    bytes: u64,
    frame: u64,
}
static AHEAD: Mutex<Option<HashMap<usize, Ahead>>> = Mutex::new(None);
/// Bytes of copies made ahead and not drawn yet (alive or not, until aged).
static IDLE_BYTES: AtomicU64 = AtomicU64::new(0);

static QUEUE: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());
static WAKE: Condvar = Condvar::new();

thread_local! {
    /// Inside a draw's making (`descriptor::host` `make_from`, `By::Draw`).
    static DRAWING: Cell<bool> = const { Cell::new(false) };
    /// A fetch on this thread made a copy ([`creating`]).
    static CREATED: Cell<bool> = const { Cell::new(false) };
}

/// `crate::shadow`: the fetch on this thread makes a new copy (read by the
/// worker; one thread-local write, whatever the switch).
#[inline]
pub(crate) fn creating() {
    CREATED.set(true);
}

/// A draw's making, until dropped (`None` off).
pub(crate) struct Drawing;

#[inline]
pub(crate) fn drawing() -> Option<Drawing> {
    if !on() {
        return None;
    }
    DRAWING.set(true);
    Some(Drawing)
}

impl Drop for Drawing {
    fn drop(&mut self) {
        DRAWING.set(false);
    }
}

/// The title wrote a buffer view's record for `[address, address + len)`,
/// left for later by its making (call with switch on; cheap when seen).
pub(crate) fn written(address: u64, len: u64) {
    if address == 0 || len == 0 {
        return;
    }
    let now = Instant::now();
    {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = noted.get(&address)
            && n.end == address + len
            && now.saturating_duration_since(n.first).as_millis() < u128::from(REHAND_MS)
        {
            return;
        }
        if noted.len() >= MOST_NOTED {
            noted.clear();
            add(C::NotedCleared, 1);
        }
        noted.insert(address, Note { end: address + len, first: now, state: State::Queued });
    }
    add(C::Handed, 1);
    add(C::HandedMb, len);
    if mode() != 2 {
        return;
    }
    start_worker();
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= MOST_QUEUED {
        add(C::QueueDrops, 1);
        return;
    }
    q.push_back((address, len));
    drop(q);
    WAKE.notify_one();
}

fn set_state(address: u64, state: State) {
    if let Some(n) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address) {
        n.state = state;
    }
}

// ---------------------------------------------------------------- the worker

fn start_worker() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("larp-bufahead".into()).spawn(worker);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "LARP_BUFFER_AHEAD: the worker was not started (nothing is made ahead)");
        }
    });
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
}

fn worker() {
    // THREAD_PRIORITY_BELOW_NORMAL: under the recording threads.
    // SAFETY: the calling thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), -1) };

    let mut frame = 0u64;
    let (mut frame_bytes, mut frame_count) = (0u64, 0u64);
    loop {
        let (address, len) = {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = q.pop_front() {
                    break item;
                }
                q = WAKE.wait_timeout(q, Duration::from_millis(500)).map(|r| r.0).unwrap_or_else(|e| e.into_inner().0);
            }
        };
        let now_frame = crate::frame::current();
        if now_frame != frame {
            (frame, frame_bytes, frame_count) = (now_frame, 0, 0);
        }
        age(now_frame);
        if frame_bytes + len > frame_mb() << 20 || frame_count >= frame_n() {
            add(C::SkipFrame, 1);
            set_state(address, State::Skipped);
            continue;
        }
        if IDLE_BYTES.load(Relaxed) > idle_mb() << 20 {
            add(C::SkipIdle, 1);
            set_state(address, State::Skipped);
            continue;
        }
        set_state(address, State::Making);
        let began = Instant::now();
        // (Whether the fetch made a copy: [`creating`] on this thread.)
        CREATED.set(false);
        let copy = crate::shadow::find(address, len);
        let made = CREATED.get();
        let ns = began.elapsed().as_nanos() as u64;
        let Some(copy) = copy else {
            add(C::NoCopy, 1);
            set_state(address, State::NoCopy);
            continue;
        };
        let id = Arc::as_ptr(&copy) as usize;
        if made {
            add(C::Made, 1);
            add(C::MadeBytes, len);
            add(C::MadeNs, ns);
            MADE_LONGEST.fetch_max(ns, Relaxed);
            frame_bytes += len;
            frame_count += 1;
            IDLE_BYTES.fetch_add(len, Relaxed);
            AHEAD
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(id, Ahead { copy: Arc::downgrade(&copy), bytes: len, frame: now_frame });
            set_state(address, State::Made(id));
        } else {
            add(C::FoundMade, 1);
            add(C::FoundNs, ns);
            set_state(address, State::Found(id));
        }
    }
}

/// Copies made ahead and not drawn for [`AGE_FRAMES`], or let go: out of the
/// account, counted never drawn.
fn age(frame: u64) {
    let mut g = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return };
    map.retain(|_, a| {
        let gone = a.copy.strong_count() == 0;
        let old = frame.saturating_sub(a.frame) > AGE_FRAMES;
        if gone || old {
            add(if gone { C::NeverLetGo } else { C::NeverAged }, 1);
            IDLE_BYTES.fetch_sub(a.bytes.min(IDLE_BYTES.load(Relaxed)), Relaxed);
            return false;
        }
        true
    });
}

// ---------------------------------------------------------------- draw-time fetches

/// A fetch of a buffer's copy begins (`Some` only inside a draw's making,
/// switch on).
#[inline]
pub(crate) fn fetch_begin() -> Option<Instant> {
    (on() && DRAWING.get()).then(Instant::now)
}

/// The draw-time fetch begun at `began` of `[address, address + len)` found
/// the copy `copy` (its address; 0 none).
pub(crate) fn fetch_end(began: Option<Instant>, address: u64, len: u64, copy: usize) {
    let Some(began) = began else { return };
    let ns = began.elapsed().as_nanos() as u64;
    if copy != 0 {
        let mut g = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = g.as_mut().and_then(|m| m.remove(&copy)) {
            add(C::Used, 1);
            IDLE_BYTES.fetch_sub(a.bytes.min(IDLE_BYTES.load(Relaxed)), Relaxed);
        }
    }
    if ns < 1_000_000 {
        return;
    }
    add(C::SlowFetch, 1);
    add(C::SlowFetchNs, ns);
    let noted = NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=address)
        .next_back()
        .filter(|(_, n)| n.end > address)
        .map(|(&start, n)| (start, n.end, n.first, n.state));
    let Some((start, end, first, state)) = noted else {
        LEAD[0].fetch_add(1, Relaxed);
        add(C::SlowNotHanded, 1);
        return;
    };
    let lead = began.saturating_duration_since(first).as_secs_f64() * 1e3;
    let bucket = match lead {
        l if l < 1.0 => 1,
        l if l < 5.0 => 2,
        l if l < 20.0 => 3,
        l if l < 100.0 => 4,
        _ => 5,
    };
    LEAD[bucket].fetch_add(1, Relaxed);
    if lead >= lead_ms() as f64 {
        add(C::Covered, 1);
    }
    if mode() != 2 {
        return;
    }
    if (start, end) != (address, address + len) {
        add(C::SlowOtherRange, 1);
        return;
    }
    match state {
        State::Queued | State::Making => add(C::SlowNotFinished, 1),
        State::Skipped => add(C::SlowSkipped, 1),
        State::Made(id) | State::Found(id) if id != copy => {
            add(C::SlowOtherCopy, 1);
            // The one made ahead still alive: the table holds two (must be zero).
            let alive = AHEAD
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(|m| m.get(&id))
                .is_some_and(|a| a.copy.strong_count() > 0);
            if alive {
                add(C::OtherCopyAlive, 1);
            }
        }
        // (Made ahead and the draw still slow: the fetch's other parts, e.g.
        // the table's lock; the view hold's fetch split says which.)
        _ => {}
    }
}

// ---------------------------------------------------------------- the line

fn line(exit: bool) {
    let c: [u64; N] =
        if exit { CT.each_ref().map(|a| a.load(Relaxed)) } else { CN.each_ref().map(|a| a.swap(0, Relaxed)) };
    let lead: [u64; 6] = if exit { LEAD.each_ref().map(|a| a.load(Relaxed)) } else { LEAD.each_ref().map(|a| a.swap(0, Relaxed)) };
    let g = |x: C| c[x as usize];
    let ms = |ns: u64| ns as f64 / 1e6;
    let mb = |b: u64| b as f64 / 1048576.0;
    let (idle_n, idle_b) = AHEAD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or((0, 0), |m| (m.len(), m.values().map(|a| a.bytes).sum::<u64>()));
    tracing::info!(
        "buffer ahead (LARP_BUFFER_AHEAD={}) {}: buffer view writes handed over {} ({:.1} MB), queue drops {}, notes \
         cleared {}; made ahead {} ({:.1} MB, {:.3} ms, longest {:.3} ms), found made already {} ({:.3} ms), no copy {}, \
         skipped for the frame cap {} / the idle cap {}; made ahead and drawn {}, never drawn: aged {} / let go {}; not \
         drawn yet now {} ({:.1} MB); DRAW FETCHES of 1 ms+ {} ({:.3} ms), lead from the record's write: none noted {}, \
         <1 ms {}, 1-5 {}, 5-20 {}, 20-100 {}, 100+ {}; covered (lead >= {} ms) {}; despite a hand-over: not finished {}, \
         skipped {}, another range {}, another copy {} (with the ahead one alive {}, must be zero); not handed {}",
        if mode() == 2 { "1" } else { "report" },
        if exit { "at exit, the whole run" } else { "the last 5 s" },
        g(C::Handed),
        mb(g(C::HandedMb)),
        g(C::QueueDrops),
        g(C::NotedCleared),
        g(C::Made),
        mb(g(C::MadeBytes)),
        ms(g(C::MadeNs)),
        ms(MADE_LONGEST.swap(0, Relaxed)),
        g(C::FoundMade),
        ms(g(C::FoundNs)),
        g(C::NoCopy),
        g(C::SkipFrame),
        g(C::SkipIdle),
        g(C::Used),
        g(C::NeverAged),
        g(C::NeverLetGo),
        idle_n,
        mb(idle_b),
        g(C::SlowFetch),
        ms(g(C::SlowFetchNs)),
        lead[0],
        lead[1],
        lead[2],
        lead[3],
        lead[4],
        lead[5],
        lead_ms(),
        g(C::Covered),
        g(C::SlowNotFinished),
        g(C::SlowSkipped),
        g(C::SlowOtherRange),
        g(C::SlowOtherCopy),
        g(C::OtherCopyAlive),
        g(C::SlowNotHanded),
    );
}
