//! `LARP_OBJECT_DIRECT` (on by default since 1.3 RC4, `=0` turns it off; Nipeno, PR #289): a buffer
//! object's copy in card memory the CPU maps (`Shadow::uploaded_copy`), and
//! the whole object written there in place at a write lock's close, where
//! that is as safe as the queued upload it replaces.
//!
//! The rule is the fed heap's (`crate::heapfeed::direct_may_write`), with
//! the object as its one stripe: the newest submission whose take of the
//! queued uploads (`owned_sends`) took an upload of the copy, or pending
//! while one waits for a take; and the first submission that can see the
//! newest write in place, numbered by the host submissions' cut
//! (`crate::heapfeed::direct_cut`). A close's upload is queued as before
//! while a queued upload of the copy has not run or a submission in flight
//! is the first to see the copy's newest write in place. The decision is
//! made under `OWNED_SENDS` (so in order with the uploads queued around it);
//! the bytes are written under the copy's own lock with `OWNED_SENDS` let
//! go, inside the close's call, so before any title submission that comes
//! after the close.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use super::{OWNED_SENDS, Shadow};

/// A copy's mark while an upload of it waits for a take.
const PENDING: u64 = u64::MAX;

/// What a buffer object's copy in card memory the CPU maps has.
pub(super) struct Direct {
    /// Where the CPU maps the copy's buffer (`len` bytes at least).
    map: usize,
    /// The newest submission whose take took an upload of the copy
    /// ([`PENDING`] while one waits), and the first one that can see its
    /// newest write in place.
    marks: [AtomicU64; 2],
    /// Held while bytes are written in place (and by the check), so two
    /// closes write in turn. Taken with `OWNED_SENDS` held, in that order only.
    lock: Mutex<()>,
}

impl Direct {
    pub(super) fn new(map: *mut u8) -> Direct {
        Direct { map: map as usize, marks: [AtomicU64::new(0), AtomicU64::new(0)], lock: Mutex::new(()) }
    }
}

/// `LARP_OBJECT_DIRECT`: since the last line, closes written in place
/// (count, bytes), and queued instead because the marks did not allow it
/// (count, bytes).
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// An upload of `shadow` was queued (under `OWNED_SENDS`): pending until a
/// take.
pub(super) fn queued(shadow: &Shadow) {
    if let Some(d) = &shadow.object_direct {
        d.marks[0].store(PENDING, Relaxed);
    }
}

/// Submission `number` took the queued uploads, `shadow`'s among them
/// (under `OWNED_SENDS`; a take empties the list).
pub(super) fn taken(shadow: &Shadow, number: u64) {
    if let Some(d) = &shadow.object_direct {
        d.marks[0].store(number, Relaxed);
    }
}

/// The close of a write lock on the buffer object whose copy `shadow` is in
/// card memory the CPU maps. If no queued upload of the copy is still to run
/// and no submission in flight is the first to see its newest write in place
/// (`crate::heapfeed::direct_may_write`), the write's mark is set under
/// `OWNED_SENDS`, the copy's own lock taken, `OWNED_SENDS` let go and title
/// memory's bytes written into the copy: true. False (nothing done): the
/// caller queues the upload as before.
pub(super) fn written(shadow: &Arc<Shadow>) -> bool {
    let (Some(d), Some(object)) = (&shadow.object_direct, &shadow.uploaded) else { return false };
    let len = shadow.len as usize;
    let sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let (finished, cut) = (crate::host::finished(), crate::heapfeed::direct_cut());
    if !crate::heapfeed::direct_may_write(d.marks[0].load(Relaxed), d.marks[1].load(Relaxed), finished, cut) {
        drop(sends);
        COUNTS[2].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(len as u64, Relaxed);
        return false;
    }
    d.marks[1].fetch_max(cut + 1, Relaxed);
    #[cfg(feature = "diagnostics")]
    check::written(shadow);
    let writing = d.lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(sends);
    // SAFETY: the copy is mapped whole at `map`, `len` bytes at least;
    // written only under `lock`.
    let into = unsafe { std::slice::from_raw_parts_mut(d.map as *mut u8, len) };
    // Diagnostics builds' check hashes what goes up: read beside, not from
    // the copy (write-combined).
    #[cfg(feature = "diagnostics")]
    {
        let mut beside = vec![0u8; len];
        if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
            beside.fill(0);
        }
        into.copy_from_slice(&beside);
        crate::bufobj::sent(object, crate::bufobj::Sent::Close, &beside);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        if !crate::host::read_title(shadow.start as *const u8, into) {
            into.fill(0);
        }
        crate::bufobj::sent(object, crate::bufobj::Sent::Close, into);
    }
    // (Drains the write-combining buffers before the lock goes.)
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    drop(writing);
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(len as u64, Relaxed);
    true
}

/// Diagnostics, `LARP_OBJECT_DIRECT`: buffer objects' copies written in
/// place against title memory. An object with no write lock open, still in
/// its class (no GPU writes), and no queued upload of its copy still to run
/// has a copy equal to title memory, unless the title wrote it without a
/// lock (`crate::bufobj`'s check counts those). Up to [`check::EACH`]
/// copies a submission, in turn, under each copy's lock.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, Weak};

    use super::Shadow;

    /// Copies compared a submission at most.
    pub(crate) const EACH: usize = 16;

    /// The copies written in place so far, by address.
    static COPIES: Mutex<Vec<(usize, Weak<Shadow>)>> = Mutex::new(Vec::new());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    /// Since the last line: compared, passed over (lock open, left, upload
    /// pending), differing copies, differing bytes.
    static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// `shadow` was written in place: compared from now on.
    pub(super) fn written(shadow: &Arc<Shadow>) {
        let at = Arc::as_ptr(shadow) as usize;
        let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        if !copies.iter().any(|(a, w)| *a == at && w.strong_count() > 0) {
            copies.retain(|(_, w)| w.strong_count() > 0);
            copies.push((at, Arc::downgrade(shadow)));
        }
    }

    /// At a submission: the next copies compared.
    pub(crate) fn sweep() {
        let picked: Vec<Arc<Shadow>> = {
            let copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
            if copies.is_empty() {
                return;
            }
            let from = NEXT.fetch_add(EACH as u64, Relaxed) as usize;
            (0..EACH.min(copies.len())).filter_map(|k| copies[(from + k) % copies.len()].1.upgrade()).collect()
        };
        let finished = crate::host::finished();
        for copy in picked {
            let (Some(object), Some(d)) = (&copy.uploaded, &copy.object_direct) else { continue };
            let pending = d.marks[0].load(Relaxed) > finished;
            if object.lock_open() || !object.in_class() || pending {
                COUNTS[1].fetch_add(1, Relaxed);
                continue;
            }
            let len = copy.len as usize;
            let _writing = d.lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut card = vec![0u8; len];
            // SAFETY: the copy is mapped whole at `map`; read only, under
            // its lock (no write in place meanwhile).
            unsafe { std::ptr::copy_nonoverlapping(d.map as *const u8, card.as_mut_ptr(), len) };
            let mut title = vec![0u8; len];
            if !crate::host::read_title(copy.start as *const u8, &mut title) {
                COUNTS[1].fetch_add(1, Relaxed);
                continue;
            }
            COUNTS[0].fetch_add(1, Relaxed);
            let differ = card.iter().zip(&title).filter(|(a, b)| a != b).count() as u64;
            if differ > 0 {
                COUNTS[2].fetch_add(1, Relaxed);
                COUNTS[3].fetch_add(differ, Relaxed);
            }
        }
    }

    /// The line, since the last one.
    pub(super) fn line() {
        let [compared, passed, copies, bytes] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
        if compared + passed > 0 {
            tracing::debug!(
                "buffer objects' copies written in place against title memory (LARP_OBJECT_DIRECT): {compared} compared, \
                 {passed} passed over (a lock open, left the class or an upload pending), {copies} differing ({bytes} bytes)"
            );
        }
    }
}

/// `LARP_OBJECT_DIRECT`'s line with the frame line, when in use.
pub(crate) fn line(frames: f64) {
    if !crate::bufobj::direct_wanted() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    check::line();
    let c: [u64; 4] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let all = c[0] + c[2];
    tracing::info!(
        "buffer objects written in place at their closes (LARP_OBJECT_DIRECT, on by default (=0 turns it off)) per frame: {:.1} ({:.2} MB); queued \
         instead, an upload pending or a submission in flight saw it {:.1} ({:.2} MB); {:.1} % in place",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
    );
}
