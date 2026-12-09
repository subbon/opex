//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are given back ([`freeing`]). The process then
//! holds what the title has allocated, not the console's worst case.
//!
//! The pages are given back before the allocator hears of the free: until
//! then no other allocation can be handed their range, and one handed a
//! neighbouring range meanwhile commits its own pages again before its
//! caller has the address.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, VirtualAlloc, VirtualFree};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// Live allocations by address: their lengths.
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// Bytes committed now and at most, pages committed by the handler, and
/// commits the host refused; then, since [`figures`] last took them, the
/// commits of [`allocated`], nanoseconds in them, the decommits of
/// [`freeing`] and nanoseconds in them (each under the live allocations'
/// lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install();
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, BTreeMap<usize, usize>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let len = len.max(1);
    let (from, to) = (at & !(PAGE - 1), (at + len).next_multiple_of(PAGE));
    let mut live = live();
    live.insert(at, len);
    // `LARP_WC_KEEP=1`: pages a free kept committed serve it with no host call.
    let keep = keep_on();
    if keep && kept_take(from, to) {
        let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
        COUNTS[1].fetch_max(now, Relaxed);
        return;
    }
    let started = std::time::Instant::now();
    // SAFETY: pages of the heap's reservation; committing a committed page
    // leaves it as it is.
    let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    if done.is_null() {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
        return;
    }
    if keep {
        kept().mark(from, to, true);
    }
    let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
    COUNTS[1].fetch_max(now, Relaxed);
}

/// The allocator object `allocator` is about to free the allocation at
/// `at`: the pages no live neighbour shares are given back.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut live = live();
    let Some(len) = live.remove(&at) else {
        return;
    };
    let below = live.range(..at).next_back().map_or(0, |(&a, &n)| a + n);
    let above = live.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let from = (at & !(PAGE - 1)).max(below.next_multiple_of(PAGE));
    let to = (at + len).next_multiple_of(PAGE).min(above & !(PAGE - 1));
    // What the commit counted and this does not give back stays counted
    // with the neighbours that share it: the figure is pages, not bytes
    // asked for, and a page two allocations share was counted by each.
    COUNTS[0].fetch_sub(((at + len).next_multiple_of(PAGE) - (at & !(PAGE - 1))) as u64, Relaxed);
    if from < to {
        // `LARP_WC_KEEP=1`: the pages stay committed, up to the budget.
        if keep_on() {
            keep_range(&live, from, to);
            return;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation that no live
        // allocation reaches; the allocator has not freed the range yet,
        // so none is handed it meanwhile.
        unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    }
}

/// Bytes of the heap committed for live allocations now and at most (a
/// page two allocations share counted for each), pages the handler
/// committed for an access outside a live allocation, and commits the host
/// refused; then per frame since the last call, commits, milliseconds in
/// them, decommits and milliseconds in them. `None` while the heap is the
/// title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS { n / 1e6 } else { n }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

// ---- LARP_WC_KEEP (ported from GIMZZY's larp fork v3.0.0) -------------------
//
// `1` (off unless set): a free's pages stay committed (kept) up to
// `LARP_WC_KEEP_MB` (64); an allocation whose pages are all committed (kept,
// or a live neighbour's) takes them with no call of the host; past the
// budget the oldest kept ranges are decommitted. Contents: a kept page shows
// what its last allocation left (the module's premise: nothing of the
// title's relies on cleared memory; on the console a freed range stays
// readable). A line every 30 s while on. Must be zero: a kept range under a
// live allocation at a trim, kept bytes over the budget after a trim.

fn keep_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_WC_KEEP").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
        if on {
            tracing::info!(
                budget_mb = keep_budget() >> 20,
                "write-combined keep (LARP_WC_KEEP=1): a free's pages stay committed up to LARP_WC_KEEP_MB, the oldest \
                 decommitted past it; an allocation whose pages are all committed takes them with no host call"
            );
            let _ = std::thread::Builder::new().name("larp-wc-keep".into()).spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    tracing::info!(
                        kept_mb = KEPT_NOW.load(Relaxed) >> 20,
                        most_mb = KEPT_MAX.load(Relaxed) >> 20,
                        served = SERVED.load(Relaxed),
                        under_live_at_trim = MBZ[0].load(Relaxed),
                        over_budget_after_trim = MBZ[1].load(Relaxed),
                        "write-combined keep (LARP_WC_KEEP=1): allocations served from kept pages so far; the last two must be zero"
                    );
                }
            });
        }
        on
    })
}

fn keep_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("LARP_WC_KEEP_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64).min(1 << 16) << 20
    })
}

/// Must be zero: kept range under a live allocation at a trim, kept bytes
/// over the budget after a trim.
static MBZ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Bytes kept now and at most; allocations served from kept so far.
static KEPT_NOW: AtomicU64 = AtomicU64::new(0);
static KEPT_MAX: AtomicU64 = AtomicU64::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);

/// The kept ranges, under the live allocations' lock always (that lock
/// first, then this).
struct Kept {
    /// Pages of the reservation known committed, a bit each from its start.
    bits: Vec<u64>,
    /// Kept ranges by start: end and age.
    ranges: BTreeMap<usize, (usize, u64)>,
    /// The same by age: (age, start).
    ages: std::collections::BTreeSet<(u64, usize)>,
    bytes: usize,
    next: u64,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept::new());

fn kept() -> std::sync::MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

impl Kept {
    const fn new() -> Kept {
        Kept { bits: Vec::new(), ranges: BTreeMap::new(), ages: std::collections::BTreeSet::new(), bytes: 0, next: 0 }
    }

    /// Bit numbers of the pages of `[from, to)`, made room for.
    fn pages(&mut self, from: usize, to: usize) -> std::ops::Range<usize> {
        let base = RANGE[0].load(Relaxed);
        if self.bits.is_empty() {
            let n = (RANGE[1].load(Relaxed) - base) / PAGE;
            self.bits = vec![0; n.div_ceil(64)];
        }
        let most = self.bits.len() * 64;
        ((from - base) / PAGE).min(most)..((to - base) / PAGE).min(most)
    }

    fn mark(&mut self, from: usize, to: usize, on: bool) {
        for i in self.pages(from, to) {
            if on {
                self.bits[i / 64] |= 1 << (i % 64);
            } else {
                self.bits[i / 64] &= !(1 << (i % 64));
            }
        }
    }

    fn all(&mut self, from: usize, to: usize) -> bool {
        let pages = self.pages(from, to);
        pages.len() == (to - from) / PAGE && pages.into_iter().all(|i| self.bits[i / 64] >> (i % 64) & 1 != 0)
    }

    fn insert(&mut self, start: usize, end: usize, age: u64) {
        self.ranges.insert(start, (end, age));
        self.ages.insert((age, start));
        self.bytes += end - start;
    }

    /// Takes `[from, to)` out of the kept ranges (what is kept either side
    /// stays, with its age).
    fn take(&mut self, from: usize, to: usize) {
        let mut hit: Vec<(usize, usize, u64)> = Vec::new();
        if let Some((&s, &(e, age))) = self.ranges.range(..from).next_back()
            && e > from
        {
            hit.push((s, e, age));
        }
        hit.extend(self.ranges.range(from..to).map(|(&s, &(e, age))| (s, e, age)));
        for (s, e, age) in hit {
            self.ranges.remove(&s);
            self.ages.remove(&(age, s));
            self.bytes -= e - s;
            if s < from {
                self.insert(s, from, age);
            }
            if e > to {
                self.insert(to, e, age);
            }
        }
    }

    fn keep(&mut self, from: usize, to: usize) {
        self.take(from, to);
        let age = self.next;
        self.next += 1;
        self.insert(from, to, age);
    }

    fn oldest(&mut self) -> Option<(usize, usize)> {
        let (_, start) = self.ages.pop_first()?;
        let (end, _) = self.ranges.remove(&start)?;
        self.bytes -= end - start;
        Some((start, end))
    }
}

/// `[from, to)` is handed out: out of the kept ranges; whether all its
/// pages are committed already (then no host call is made).
fn kept_take(from: usize, to: usize) -> bool {
    let mut k = kept();
    k.take(from, to);
    KEPT_NOW.store(k.bytes as u64, Relaxed);
    let all = k.all(from, to);
    if all {
        SERVED.fetch_add(1, Relaxed);
    }
    all
}

/// A free's pages `[from, to)` kept; past the budget the oldest kept are
/// decommitted. `live` is the live allocations (their lock held).
fn keep_range(live: &BTreeMap<usize, usize>, from: usize, to: usize) {
    let budget = keep_budget();
    let mut k = kept();
    k.keep(from, to);
    while k.bytes > budget {
        let Some((s, e)) = k.oldest() else { break };
        // A live allocation's pages are never kept (`kept_take` takes them
        // out when it is handed out); one found here is left committed.
        if live.range(..e).next_back().is_some_and(|(&a, &n)| (a + n).next_multiple_of(PAGE) > s) {
            MBZ[0].fetch_add(1, Relaxed);
            continue;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation that no live
        // allocation reaches (checked above, under the live lock).
        unsafe { VirtualFree(s as *mut _, e - s, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
        k.mark(s, e, false);
    }
    if k.bytes > budget {
        MBZ[1].fetch_add(1, Relaxed);
    }
    KEPT_NOW.store(k.bytes as u64, Relaxed);
    KEPT_MAX.fetch_max(k.bytes as u64, Relaxed);
}

/// Installs the handler for an access of the heap outside a live
/// allocation, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: a page of the heap's reservation. No lock is taken: a
        // free giving the same page back at this moment leaves it to fault
        // once more.
        if unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[2].fetch_add(1, Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = what == 1,
                "write-combined heap: an access outside a live allocation, its page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}

#[cfg(test)]
mod keep_tests {
    use super::Kept;

    #[test]
    fn kept_ranges_split_and_age() {
        let mut k = Kept::new();
        k.keep(0x1000, 0x5000);
        k.keep(0x8000, 0x9000);
        assert_eq!(k.bytes, 0x5000);
        // Taking the middle leaves both sides with the first one's age.
        k.take(0x2000, 0x3000);
        assert_eq!(k.bytes, 0x4000);
        assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
        assert_eq!(k.oldest(), Some((0x3000, 0x5000)));
        assert_eq!(k.oldest(), Some((0x8000, 0x9000)));
        assert_eq!((k.oldest(), k.bytes), (None, 0));
        // Keeping over a kept range replaces it.
        k.keep(0x1000, 0x3000);
        k.keep(0x2000, 0x4000);
        assert_eq!(k.bytes, 0x3000);
        assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
    }
}
