//! `LARP_RT_STRUCT_CACHE=report|verify|1` (6 Dec 2026): a rehydrate of a
//! structure the layer has already built from the same inputs takes the
//! built one instead of a full build on the card.
//!
//! Ported from GIMZZY's larp fork v3.0.0 (GPL-3.0-or-later).
//!
//! The title loads prebuilt bottom levels (its rehydrate call); the layer
//! builds each in full from the description's inputs ([`super::rehydrated`]),
//! into a range of a slab ([`super::Lease`]) with its positions' copy in the
//! pool ([`super::Range`]). What the host builds depends only on: the
//! D3D12 build flags (the title's), each geometry's description (its flags,
//! formats, counts, stride, corner swap, transform present), each
//! transform's 48 bytes, and the bytes of the vertices (with a quantised
//! geometry's 32-byte header) and indices the descriptions name. The key
//! ([`Key`], 128 bits, two multiply-xorshift lanes) is made of exactly
//! those, with the buffers' addresses left out (a reload elsewhere matches),
//! and made cheap by sampling the buffers' bytes: a buffer up to 8 KiB whole,
//! else its first and last 4 KiB and 32 runs of 256 bytes spread evenly
//! between (at most 16 KiB read per buffer, from title memory). Not keyed
//! (counted, built as before): top levels, structures built with
//! `ALLOW_UPDATE` (an update would write the shared one), buffers in memory
//! the GPU owns or in a piece (their bytes are not in title memory),
//! unreadable descriptions.
//!
//! `report`: keys are kept as `1` would keep them (same bound and age); the
//! rehydrates whose key was kept are counted with their MB (what `1` would
//! not build), and of them those whose buffers moved.
//! `verify`: as `report`, and each keyed rehydrate also hashes its buffers'
//! bytes in full; a kept key whose full hash differs is counted (must be
//! zero: the sampled key took two different inputs as one). Everything is
//! still built.
//! `1`: a rehydrate whose key is kept, and whose structure's build has been
//! sent (the list that built it was submitted), maps the kept structure at
//! its name: the same slab range, positions copy and compacted size, no
//! card work. A range kept here is never built into again in place
//! ([`super::Lease::cached`]).
//!
//! Bound: `LARP_RT_STRUCT_CACHE_MB` (default 64) of slab ranges and
//! positions copies kept; an entry not used for `LARP_RT_STRUCT_CACHE_SECS`
//! (default 30) goes, and the least recently used go past the bound. What
//! it displaces: card memory of structures the title no longer has loaded
//! (the slabs are ray tracing's card memory, `crate::hostmem` RayTracing;
//! the copies hold tiles of the reserved positions' pool). When the pool or
//! a slab cannot be had, the whole cache is let go first ([`relieve`]) and
//! the ask made again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Lease, PostBuild};

pub(crate) const OFF: u8 = 0;
pub(crate) const REPORT: u8 = 1;
pub(crate) const VERIFY: u8 = 2;
pub(crate) const LIVE: u8 = 3;

/// The switch, read once.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("LARP_RT_STRUCT_CACHE").unwrap_or_default();
        let mode = match text.trim() {
            "" | "0" | "off" => OFF,
            "report" => REPORT,
            "verify" => VERIFY,
            "1" | "on" => LIVE,
            other => {
                tracing::warn!("LARP_RT_STRUCT_CACHE={other} is not report, verify or 1; off");
                OFF
            }
        };
        if mode != OFF {
            tracing::info!(
                mode = text.trim(),
                mb = bound() >> 20,
                secs = age().as_secs(),
                "LARP_RT_STRUCT_CACHE: rehydrated structures kept by their inputs"
            );
        }
        mode
    })
}

fn bound() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("LARP_RT_STRUCT_CACHE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64)
    }) << 20
}

fn age() -> std::time::Duration {
    static SECS: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_secs(*SECS.get_or_init(|| {
        std::env::var("LARP_RT_STRUCT_CACHE_SECS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(30)
    }))
}

// ---- the key ----

/// Two 64-bit lanes over little-endian words, each its own multiplier and seed.
struct Hasher([u64; 2]);

impl Hasher {
    const K: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F];

    fn new(seed: u64) -> Hasher {
        Hasher([seed ^ 0x243F_6A88_85A3_08D3, seed.rotate_left(32) ^ 0x1319_8A2E_0370_7344])
    }

    fn word(&mut self, w: u64) {
        for (h, k) in self.0.iter_mut().zip(Self::K) {
            let x = (*h ^ w).wrapping_mul(k);
            *h = x ^ (x >> 31) ^ (x << 17);
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            self.word(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(w) ^ ((rest.len() as u64) << 56));
        }
        self.word(b.len() as u64);
    }

    fn finish(&self) -> Key {
        Key(self.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key([u64; 2]);

/// A rehydrate's key and what goes with it: its bytes in inputs, a hash of its buffers'
/// addresses (to tell a reload elsewhere), and in `verify` the full hash of its buffers.
pub(super) struct Keyed {
    key: Key,
    places: u64,
    full: Option<Key>,
}

/// Why a rehydrate was not keyed.
const W_TOP: usize = 0;
const W_UPDATE: usize = 1;
const W_OWNED: usize = 2;
const W_UNREADABLE: usize = 3;

/// The title memory `[at, at + len)` of a geometry's buffer, readable from title memory:
/// not a piece, not memory the GPU owns.
fn readable(at: u64, len: u64) -> Result<(), usize> {
    if len == 0 {
        return Ok(());
    }
    if crate::pieces::holds(at, len) || crate::regions::owned(at as usize, len as usize) {
        return Err(W_OWNED);
    }
    Ok(())
}

/// Hashes `len` bytes at `at` into `h`: up to 8 KiB whole, else sampled (module comment);
/// `full`: whole, in 64 KiB reads.
fn content(h: &mut Hasher, at: u64, len: u64, full: bool) -> Result<(), usize> {
    let mut buf = Vec::new();
    let mut take = |h: &mut Hasher, from: u64, n: u64| -> Result<(), usize> {
        buf.resize(n as usize, 0);
        if !crate::host::read_into((at + from) as *const u8, &mut buf) {
            return Err(W_UNREADABLE);
        }
        h.word(from);
        h.bytes(&buf);
        Ok(())
    };
    if full || len <= 8 << 10 {
        let mut from = 0;
        while from < len {
            let n = (len - from).min(64 << 10);
            take(h, from, n)?;
            from += n;
        }
    } else {
        take(h, 0, 4 << 10)?;
        let span = len - (8 << 10);
        for k in 0..32u64 {
            let from = (4 << 10) + (span * k / 32) / 256 * 256;
            take(h, from, 256u64.min(len - (4 << 10) - from))?;
        }
        take(h, len - (4 << 10), 4 << 10)?;
    }
    h.word(len);
    Ok(())
}

/// The key of the rehydrate description at `d` ([`super::rehydrated`]: inputs at +8), or why
/// none (counted).
pub(super) fn key(d: u64) -> Option<Keyed> {
    let made = key_of(d);
    match made {
        Ok(k) => {
            add(K_KEYED, 1);
            Some(k)
        }
        Err(w) => {
            add(K_UNKEYED + w, 1);
            None
        }
    }
}

fn key_of(d: u64) -> Result<Keyed, usize> {
    let h = super::header(d + 8).map_err(|_| W_UNREADABLE)?;
    if h.top {
        return Err(W_TOP);
    }
    if h.flags & 0x1 != 0 {
        return Err(W_UPDATE);
    }
    let full = mode() == VERIFY;
    let mut k = Hasher::new(1);
    let mut f = Hasher::new(2);
    let mut places = Hasher::new(3);
    k.word(u64::from(h.flags));
    k.word(u64::from(h.count));
    for i in 0..u64::from(h.count.min(super::MOST_GEOMETRIES)) {
        let g = h.descs + i * 56;
        let mut raw = super::read::<[u64; 7]>(g).ok_or(W_UNREADABLE)?;
        let desc = super::describe(g, 0).map_err(|_| W_UNREADABLE)?;
        // The addresses out: the transform's (+8; its bytes are keyed instead, and whether it
        // is there), the index and vertex buffers' (+32, +40).
        raw[1] = u64::from(raw[1] != 0);
        raw[4] = 0;
        raw[5] = 0;
        for w in raw {
            k.word(w);
        }
        places.word(desc.ib);
        places.word(desc.vb);
        if desc.transform != 0 {
            let t = super::read::<[u64; 6]>(desc.transform).ok_or(W_UNREADABLE)?;
            for w in t {
                k.word(w);
            }
        }
        if desc.vertices > 0 {
            let len = u64::from(desc.vertices - 1) * desc.stride + super::vertex_bytes(desc.vertex_format);
            let (at, len) = if desc.vertex_format == 16 {
                (desc.vb.checked_sub(super::HEADER).ok_or(W_UNREADABLE)?, len + super::HEADER)
            } else {
                (desc.vb, len)
            };
            readable(at, len)?;
            content(&mut k, at, len, false)?;
            if full {
                content(&mut f, at, len, true)?;
            }
        }
        let indices = match desc.index_format {
            0 => 0,
            57 => u64::from(desc.indices) * 2,
            42 => u64::from(desc.indices) * 4,
            _ => crate::bvh::packed_indices(desc.ib),
        };
        if desc.index_format != 0 {
            if indices == 0 {
                return Err(W_UNREADABLE);
            }
            readable(desc.ib, indices)?;
            content(&mut k, desc.ib, indices, false)?;
            if full {
                content(&mut f, desc.ib, indices, true)?;
            }
        }
    }
    Ok(Keyed { key: k.finish(), places: places.finish().0[0], full: full.then(|| f.finish()) })
}

// ---- the cache ----

struct Entry {
    /// Slab range and positions copy bytes it holds (in `report` and `verify`, what `1` would).
    bytes: u64,
    used: std::time::Instant,
    places: u64,
    full: Option<Key>,
    kept: Option<Kept>,
}

/// What `1` keeps of a built structure.
struct Kept {
    lease: Arc<Lease>,
    range: Option<super::OwnedRange>,
    compacted: Option<(Arc<PostBuild>, u32)>,
    compactable: bool,
    /// The list that built it was submitted.
    sent: Arc<AtomicBool>,
}

// SAFETY: D3D12 objects are free-threaded; the post-build mapping is only read.
unsafe impl Send for Kept {}

struct Cache {
    by_key: HashMap<Key, Entry>,
    bytes: u64,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Cache) -> R) -> R {
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    f(c.get_or_insert_with(|| Cache { by_key: HashMap::new(), bytes: 0 }))
}

/// What a hit maps at the name.
pub(super) struct Hit {
    pub(super) lease: Arc<Lease>,
    pub(super) range: Option<super::OwnedRange>,
    pub(super) compacted: Option<(Arc<PostBuild>, u32)>,
    pub(super) compactable: bool,
}

/// Before the rehydrate of `keyed` is built: in `1`, the kept structure if there is one whose
/// build was sent; in `report` and `verify`, counted (and compared) only. `None`: build it.
pub(super) fn look(keyed: &Keyed) -> Option<Hit> {
    let now = std::time::Instant::now();
    let (hit, gone) = with(|c| {
        let gone = age_out(c, now);
        let Some(e) = c.by_key.get_mut(&keyed.key) else {
            add(K_MISSES, 1);
            return (None, gone);
        };
        e.used = now;
        if e.places != keyed.places {
            add(K_HITS_MOVED, 1);
        }
        if let (Some(a), Some(b)) = (&e.full, &keyed.full) {
            add(K_COMPARED, 1);
            if a != b {
                add(K_MISMATCH, 1);
            }
        }
        let hit = match &e.kept {
            Some(k) if k.sent.load(Ordering::Acquire) => Some(Hit {
                lease: k.lease.clone(),
                range: k.range.as_ref().map(super::OwnedRange::share),
                compacted: k.compacted.clone(),
                compactable: k.compactable,
            }),
            Some(_) => {
                add(K_UNSENT, 1);
                None
            }
            None => None,
        };
        add(K_HITS, 1);
        add(K_HIT_BYTES, e.bytes);
        (hit, gone)
    });
    drop(gone);
    if hit.is_some() {
        add(K_REUSED, 1);
    }
    hit
}

/// After the rehydrate of `keyed` was recorded for the structure now at `dest` (`l`: the
/// title's host list it was recorded for, whose submission sends it): kept.
pub(super) fn built(l: &crate::host::HostList, dest: u64, keyed: Keyed, result_bytes: u64) {
    let now = std::time::Instant::now();
    let kept = if mode() == LIVE {
        let m = super::map();
        let Some(s) = m.as_ref().and_then(|m| m.get(&dest)).filter(|s| !s.top && !s.updatable) else { return };
        let Some(lease) = s.lease.clone() else { return };
        lease.cached.store(true, Ordering::Relaxed);
        let sent = Arc::new(AtomicBool::new(false));
        Some(Kept {
            lease,
            range: s.range.as_ref().map(super::OwnedRange::share),
            compacted: s.compacted.clone(),
            compactable: s.compactable,
            sent,
        })
    } else {
        None
    };
    if let Some(k) = &kept {
        let sent = k.sent.clone();
        l.defer_host(move || sent.store(true, Ordering::Release));
    }
    let bytes = kept.as_ref().map_or(result_bytes, |k| k.lease.len + k.range.as_ref().map_or(0, |r| r.arc().len));
    let gone = with(|c| {
        let mut gone = Vec::new();
        if let Some(old) = c.by_key.insert(keyed.key, Entry { bytes, used: now, places: keyed.places, full: keyed.full, kept }) {
            c.bytes -= old.bytes;
            gone.push(old);
        }
        c.bytes += bytes;
        add(K_KEPT, 1);
        // Past the bound: the least recently used go.
        while c.bytes > bound() {
            let Some(&oldest) = c.by_key.iter().min_by_key(|(_, e)| e.used).map(|(k, _)| k) else { break };
            if let Some(e) = c.by_key.remove(&oldest) {
                c.bytes -= e.bytes;
                add(K_EVICTED, 1);
                gone.push(e);
            }
        }
        gone
    });
    // (ranges and leases go back outside the cache's lock)
    drop(gone);
}

/// Entries not used for [`age`] taken out (given back by the caller, outside the lock).
fn age_out(c: &mut Cache, now: std::time::Instant) -> Vec<Entry> {
    let old: Vec<Key> = c.by_key.iter().filter(|(_, e)| now.duration_since(e.used) > age()).map(|(k, _)| *k).collect();
    let mut gone = Vec::with_capacity(old.len());
    for k in old {
        if let Some(e) = c.by_key.remove(&k) {
            c.bytes -= e.bytes;
            add(K_AGED, 1);
            gone.push(e);
        }
    }
    gone
}

/// The pool or a slab could not be had: everything kept goes (its structures stay where the
/// title still has them mapped). Whether anything went.
pub(super) fn relieve() -> bool {
    if mode() != LIVE {
        return false;
    }
    let gone: Vec<Entry> = {
        let Ok(mut c) = CACHE.try_lock() else { return false };
        let Some(c) = c.as_mut() else { return false };
        c.bytes = 0;
        c.by_key.drain().map(|(_, e)| e).collect()
    };
    let any = gone.iter().any(|e| e.kept.is_some());
    add(K_RELIEVED, gone.len() as u64);
    drop(gone);
    any
}

// ---- counts ----

const K_KEYED: usize = 0;
const K_UNKEYED: usize = 1; // + a `W_`
const K_MISSES: usize = 5;
const K_HITS: usize = 6;
const K_HIT_BYTES: usize = 7;
const K_HITS_MOVED: usize = 8;
const K_REUSED: usize = 9;
const K_UNSENT: usize = 10;
const K_KEPT: usize = 11;
const K_EVICTED: usize = 12;
const K_AGED: usize = 13;
const K_RELIEVED: usize = 14;
const K_COMPARED: usize = 15;
/// Must be zero (`verify`).
const K_MISMATCH: usize = 16;
static K: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

fn add(at: usize, n: u64) {
    K[at].fetch_add(n, Ordering::Relaxed);
}

/// The line, per frame (every build; only with the switch set).
pub(crate) fn log(frames: f64) {
    let k = K.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let m = mode();
    if m == OFF {
        return;
    }
    let (entries, bytes) = {
        let c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        c.as_ref().map_or((0, 0), |c| (c.by_key.len(), c.bytes))
    };
    let f = |i: usize| k[i] as f64 / frames.max(1.0);
    tracing::info!(
        "LARP_RT_STRUCT_CACHE={} per frame: rehydrates keyed {:.2}, not keyed {:.2} (top level {:.2}, with ALLOW_UPDATE \
         {:.2}, buffers in GPU-owned memory or pieces {:.2}, unreadable {:.2}); key kept (a rebuild {} reuse) {:.2}, \
         {:.2} MB, of them the buffers moved {:.2}; reused {:.2}, kept but its build not sent yet {:.2}; new {:.2}; \
         let go: past the bound {:.2}, aged {:.2}, for room {:.2}; kept now {} ({:.1} MB of {} MB); full hashes \
         compared {:.2}; must be 0: same key, other inputs {}",
        match m {
            REPORT => "report",
            VERIFY => "verify",
            _ => "1",
        },
        f(K_KEYED),
        f(K_UNKEYED) + f(K_UNKEYED + 1) + f(K_UNKEYED + 2) + f(K_UNKEYED + 3),
        f(K_UNKEYED + W_TOP),
        f(K_UNKEYED + W_UPDATE),
        f(K_UNKEYED + W_OWNED),
        f(K_UNKEYED + W_UNREADABLE),
        if m == LIVE { "taken as" } else { "that would" },
        f(K_HITS),
        f(K_HIT_BYTES) / 1048576.0,
        f(K_HITS_MOVED),
        f(K_REUSED),
        f(K_UNSENT),
        f(K_MISSES),
        f(K_EVICTED),
        f(K_AGED),
        f(K_RELIEVED),
        entries,
        bytes as f64 / 1048576.0,
        bound() >> 20,
        f(K_COMPARED),
        k[K_MISMATCH],
    );
}

#[cfg(test)]
mod tests {
    use super::{Hasher, Key, content};

    fn key(b: &[u8], full: bool) -> Key {
        let mut h = Hasher::new(1);
        content(&mut h, b.as_ptr() as u64, b.len() as u64, full).unwrap();
        h.finish()
    }

    #[test]
    fn sampled_key_reads_the_ends_and_runs_and_full_reads_all() {
        let a = vec![7u8; 64 << 10];
        // in the first 4 KiB: sampled
        let mut b = a.clone();
        b[10] = 8;
        assert_ne!(key(&a, false), key(&b, false));
        // between the first two runs (4096..4352 and 5888..6144): not sampled, which `verify` counts
        let mut c = a.clone();
        c[5096] = 8;
        assert_eq!(key(&a, false), key(&c, false));
        assert_ne!(key(&a, true), key(&c, true));
        // small buffers are read whole
        assert_ne!(key(&a[..8 << 10], false), key(&c[..8 << 10], false));
    }
}
