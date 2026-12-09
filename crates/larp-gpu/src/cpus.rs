//! CPU topology helpers for hybrid processors and bulk worker placement (`LARP_BULK_CORES`).

use std::sync::OnceLock;

/// The process's affinity mask (0: not told) and its processor count.
fn process_mask() -> (usize, usize) {
    static MASK: OnceLock<(usize, usize)> = OnceLock::new();
    *MASK.get_or_init(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let (mut process, mut system) = (0usize, 0usize);
        // SAFETY: out pointers to locals; the pseudo handle needs no closing.
        let told = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0;
        let usable = in_mask(told.then_some(process), all);
        (if told { process } else { 0 }, usable)
    })
}

/// The processors of `mask` (none: `all`), never more than `all` and at least 1.
fn in_mask(mask: Option<usize>, all: usize) -> usize {
    match mask {
        Some(mask) if mask != 0 => (mask.count_ones() as usize).min(all).max(1),
        _ => all.max(1),
    }
}

/// The slow cores of `cores` (every efficiency class but the fastest) within
/// `allowed`; `None` where all are of one class or that leaves none or all.
fn slow_of(cores: &[(u8, u64)], allowed: u64) -> Option<u64> {
    let fastest = cores.iter().map(|c| c.0).max()?;
    let slow = cores.iter().filter(|c| c.0 != fastest).fold(0u64, |all, c| all | c.1) & allowed;
    (slow != 0 && slow != allowed).then_some(slow)
}

/// A hybrid PC's slow cores (E-cores) within the process's processors, as a
/// mask; `None` on a PC whose cores are all of one class.
pub fn slow_cores() -> Option<usize> {
    static SLOW: OnceLock<Option<usize>> = OnceLock::new();
    *SLOW.get_or_init(|| {
        let allowed = process_mask().0 as u64;
        slow_of(&system_cores()?, if allowed == 0 { u64::MAX } else { allowed }).map(|m| m as usize)
    })
}

/// `LARP_BULK_CORES` (ported from GIMZZY's larp fork, off unless set): the
/// layer's bulk workers (pipeline makers, the blob writer, storage decode)
/// kept off a hybrid PC's fast cores. `report`: the mask is said, nothing
/// bound; `1`: each worker binds itself to [`slow_cores`] as it starts;
/// `after_warm`: as `1` once the pipeline warm at the menu is over
/// ([`WARM_OVER`]). A PC whose cores are all alike binds nothing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BulkMode {
    Off,
    Report,
    On,
    AfterWarm,
}

pub fn bulk_mode() -> BulkMode {
    static MODE: OnceLock<BulkMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_BULK_CORES").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("0") => BulkMode::Off,
        Ok("report") => BulkMode::Report,
        Ok("1") => BulkMode::On,
        Ok("after_warm") => BulkMode::AfterWarm,
        Ok(other) => {
            tracing::warn!("bulk cores: LARP_BULK_CORES={other} is none of report, 1 and after_warm; off");
            BulkMode::Off
        }
    })
}

/// The pipeline warm at the menu is over (set when the menu hold ends).
pub static WARM_OVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Says a bulk pool's start once: its threads and the mask its workers bind to.
pub fn bulk_pool(pool: &'static str, threads: usize) {
    let mode = bulk_mode();
    if mode == BulkMode::Off {
        return;
    }
    match slow_cores() {
        Some(mask) => tracing::info!(
            pool,
            threads,
            mode = ?mode,
            mask = format_args!("{mask:#x}"),
            "bulk cores (LARP_BULK_CORES): this pool's workers {} to the slow cores",
            if mode == BulkMode::Report { "would be bound (report: nothing bound)" } else { "are bound" }
        ),
        None => tracing::info!(
            pool,
            threads,
            mode = ?mode,
            "bulk cores (LARP_BULK_CORES): the PC has no slow cores apart from its fast ones (not hybrid); nothing is bound"
        ),
    }
}

/// Binds the calling bulk worker to [`slow_cores`] by [`bulk_mode`]: called
/// as it starts and before each job (one thread-local load once settled), so
/// `after_warm` binds it at its first job after the warm.
pub fn bulk_thread(pool: &'static str) {
    use std::sync::atomic::Ordering::Relaxed;
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if DONE.get() {
        return;
    }
    let mode = bulk_mode();
    let Some(mask) = slow_cores().filter(|_| matches!(mode, BulkMode::On | BulkMode::AfterWarm)) else {
        DONE.set(true);
        return;
    };
    if mode == BulkMode::AfterWarm && !WARM_OVER.load(Relaxed) {
        return;
    }
    DONE.set(true);
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    // SAFETY: the calling thread's pseudo handle and a mask within the process's.
    let before = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
    static SAID: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&pool) {
        said.push(pool);
        if before == 0 {
            tracing::warn!(pool, error = %std::io::Error::last_os_error(), "bulk cores: the host refused to bind a worker");
        } else {
            tracing::info!(pool, now = format_args!("{mask:#x}"), "bulk cores: this pool's workers are bound to the slow cores");
        }
    }
}

/// Each core's efficiency class and processors (group 0), from
/// `GetLogicalProcessorInformationEx`; `None` where the system does not say
/// or has more than one processor group.
fn system_cores() -> Option<Vec<(u8, u64)>> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
    };
    let mut len = 0u32;
    // SAFETY: a null buffer asks for the size.
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len)
    };
    // (In 8-byte words: the records hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer holds `len` bytes.
    if len == 0
        || unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                words.as_mut_ptr().cast(),
                &mut len,
            )
        } == 0
    {
        return None;
    }
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take(len as usize)
        .collect();
    parse_cores(&bytes)
}

/// `RelationProcessorCore` records: `{ Relationship: u32, Size: u32,
/// Flags: u8, EfficiencyClass: u8, Reserved: [u8; 20], GroupCount: u16,
/// GroupMask: [GROUP_AFFINITY] }`, a `GROUP_AFFINITY` being its mask (8
/// bytes) and group (2) from offset 32. `None` on a cut record, a core in
/// another group, or none.
fn parse_cores(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let word = |at: usize, n: usize| {
        buf[at..at + n]
            .iter()
            .rev()
            .fold(0u64, |v, &b| v << 8 | u64::from(b))
    };
    let mut cores = Vec::new();
    let mut at = 0;
    while at + 8 <= buf.len() {
        let size = word(at + 4, 4) as usize;
        if size < 48 || at + size > buf.len() {
            return None;
        }
        if word(at, 4) == 0 {
            if word(at + 30, 2) != 1 || word(at + 40, 2) != 0 {
                return None;
            }
            cores.push((buf[at + 9], word(at + 32, 8)));
        }
        at += size;
    }
    (!cores.is_empty()).then_some(cores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_cores_are_the_slower_classes_within_the_mask() {
        // 2 P-cores with SMT (class 1), 4 E-cores (class 0).
        let hybrid = [(1, 0b11), (1, 0b1100), (0, 1 << 4), (0, 1 << 5), (0, 1 << 6), (0, 1 << 7)];
        assert_eq!(slow_of(&hybrid, 0xff), Some(0xf0));
        assert_eq!(slow_of(&hybrid, 0x3f), Some(0x30));
        // All alike, or nothing slow left within the mask, or nothing fast.
        assert_eq!(slow_of(&[(0, 0b11), (0, 0b1100)], 0xf), None);
        assert_eq!(slow_of(&hybrid, 0x0f), None);
        assert_eq!(slow_of(&hybrid, 0xf0), None);
    }

    #[test]
    fn counts_the_mask() {
        assert_eq!(in_mask(Some(0xffff), 16), 16);
        assert_eq!(in_mask(Some(0x3f), 16), 6);
        assert_eq!(in_mask(None, 12), 12);
        assert_eq!(in_mask(Some(0), 12), 12);
        assert_eq!(in_mask(None, 0), 1);
    }
}
