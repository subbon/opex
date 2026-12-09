//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The busiest ones are replaced in the title's code the first time they
//! fault, so that they never fault again (ported from DILIH): `monitorx` and
//! `mwaitx` by a no-op and `pause` (`LARP_PATCH_WAITS=0`: emulated each
//! time), the zeroing loop by a jump to the same loop with plain stores
//! (`LARP_PATCH_CLZERO=0`: emulated each time). On DILIH's runs they raised
//! 25,000 to 28,000 exceptions a second each. A processor that has the
//! instructions never faults on them, and nothing is replaced there.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualProtect, VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// Where an instruction faulted, bytes another thread wrote over it
    /// after this one faulted, so the thread resumes at the same address: a
    /// short jump over a `clwb` ([`jump_over`]: two bytes, to the end of an
    /// instruction a `clwb` can be), or what replaces a wait or a zeroing
    /// loop ([`wait_patch`], [`patch_clzero`]: `nop dword [rax]`, `pause`, a
    /// `jmp rel32`). None of them faults of itself.
    Replaced,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced meanwhile", 1 << 9),
        }
    }
}

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        Code::Jmp_rel32_64 | Code::Pause => Some(Op::Replaced),
        Code::Nop_rm32 if ins.len() == 3 => Some(Op::Replaced),
        _ => None,
    };
    Decoded { op, next, short }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(add) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        add.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && add.op0_kind() == OpKind::Register
        && add.op0_register() == Register::RAX
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    if !adds {
        return Tail::Not;
    }
    let Some(cmp) = next() else {
        return Tail::Short;
    };
    let limit = match cmp.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if cmp.op0_kind() == OpKind::Register
                && cmp.op1_kind() == OpKind::Register
                && cmp.op0_register() == Register::RAX
                && cmp.op1_register() != Register::RAX =>
        {
            gpr_number(cmp.op1_register())
        }
        _ => None,
    };
    let Some(limit) = limit else { return Tail::Not };
    let Some(jb) = next() else { return Tail::Short };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
        Tail::Loop {
            limit,
            end: jb.next_ip(),
        }
    } else {
        Tail::Not
    }
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); 4],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); 4],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, and whether that page is readable.
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [Option<(u64, bool)>; 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [None; 4],
        next: 0,
    };

    fn get(&self, at: u64) -> Option<bool> {
        self.slots
            .iter()
            .flatten()
            .find(|(a, _)| *a == at)
            .map(|(_, readable)| *readable)
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = Some((at, readable));
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::Cell<Regions> = const { std::cell::Cell::new(Regions::EMPTY) };
    static ANSWERS: std::cell::Cell<Answers> = const { std::cell::Cell::new(Answers::EMPTY) };
}

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing a `clwb` (see [`jump_over`]).
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let mut bytes = [0u8; WINDOW];
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
    if decoded.short && room < WINDOW && next_page_readable(rip) {
        // SAFETY: the rest of the window lies in the page after `Rip`'s,
        // which Windows said is readable.
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW) };
        decoded = classify(&bytes, rip);
    }
    let Some(op) = decoded.op else { return 0 };
    let len = (decoded.next.wrapping_sub(rip) as usize).min(WINDOW);
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, decoded.next, bytes.get(..len).unwrap_or(&[])) } {
        return 0;
    }
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::debug!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        tracing::debug!(
            emulated = count,
            memory_queries = QUERIES.load(Relaxed),
            zeroed_mib = ZEROED.load(Relaxed) >> 20,
            replaced = PATCHED.load(Relaxed),
            "console instructions"
        );
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it, `code` its bytes.
/// False when it cannot be done (memory that may not be written), `ctx` then
/// unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64, code: &[u8]) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_none() {
                return false;
            }
            // SAFETY: the line lies in a region Windows said is writable
            // (lines are aligned, regions are whole pages).
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
        }
        Op::ZeroLoop { limit } => {
            let Some(limit) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            // Replaced by plain stores, the loop does not fault again; this
            // pass is still done here.
            // SAFETY: the title's code, where the loop's `clzero` just faulted.
            if patches_clzero() && unsafe { patch_clzero(ctx.Rip, code) } {
                replaced(op, ctx.Rip);
            }
            // SAFETY: forwarded from the caller.
            return unsafe { zero(ctx, limit, next) };
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx | Op::Mwaitx => {
            // Without a prefix (3 bytes) the instruction is replaced by a
            // wait for nothing, as the emulation is.
            if let (&[a, b, c], Some(new)) = (code, wait_patch(op))
                && patches_waits()
                // SAFETY: the title's code, where the instruction just faulted.
                && unsafe { patch(ctx.Rip, [a, b, c], new) }
            {
                replaced(op, ctx.Rip);
            }
            if op == Op::Mwaitx {
                std::hint::spin_loop();
            }
        }
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable: committed, read-write or execute-read-write (a
/// caching modifier aside; a guard page is not). Asks Windows only when the
/// thread remembers no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| {
        let mut regions = r.get();
        let end = regions.find(at);
        r.set(regions);
        end
    });
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let info = query(at)?;
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let _ = REGIONS.try_with(|r| {
        let mut regions = r.get();
        regions.remember(start, end);
        r.set(regions);
    });
    Some(end)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    if let Ok(Some(readable)) = ANSWERS.try_with(|a| a.get().get(rip)) {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        answers.put(rip, readable);
        a.set(answers);
    });
    readable
}

/// Places replaced in the title's code (diagnostics).
#[cfg(windows)]
static PATCHED: AtomicU64 = AtomicU64::new(0);

/// Whether `monitorx` and `mwaitx` are replaced in the title's code the first
/// time they fault (`monitorx` by a 3-byte no-op, `mwaitx` by `pause` and a
/// no-op): emulated, each pass of the title's wait loop is a trip into
/// Windows and back, and no lighter a wait. `LARP_PATCH_WAITS=0`: emulated
/// each time.
#[cfg(windows)]
fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PATCH_WAITS").is_none_or(|v| v != "0"))
}

/// Whether the zeroing loop ([`Op::ZeroLoop`]) is replaced the first time it
/// faults by a jump to the same loop with plain stores ([`clzero_stub`]).
/// `LARP_PATCH_CLZERO=0`: emulated each time.
#[cfg(windows)]
fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PATCH_CLZERO").is_none_or(|v| v != "0"))
}

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(op: Op) -> Option<[u8; 3]> {
    match op {
        Op::Monitorx => Some([0x0f, 0x1f, 0x00]),
        Op::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// `jmp rel32` at `at` to `to`, if it reaches.
fn jump(at: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from((to as i64).wrapping_sub((at as i64).wrapping_add(5))).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The 12-byte zeroing loop at `at` (`clzero`, `add rax, 40h`, `cmp`, `jb`)
/// with plain stores, as code at `stub`: every register and the flags come
/// out as the loop leaves them. `cmp` is its `cmp rax, reg` (`39 /r`, the
/// register not RAX); `None` for another form. The scratch register is saved
/// on the stack and back before the compare, whose register it may be.
fn clzero_stub(at: u64, stub: u64, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c)
        || cmp[1] != 0x39
        || cmp[2] & 0xc7 != 0xc0
        || (cmp[0] == 0x48 && cmp[2] == 0xc0)
    {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 40h
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len() as u64;
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at`
/// replaced; `None` where they do not all lie in those 16.
fn with_patch(word: u128, at: u64, patch: &[u8]) -> Option<u128> {
    let offset = (at & 15) as usize;
    let mut bytes = word.to_le_bytes();
    bytes.get_mut(offset..offset + patch.len())?.copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// Room for [`clzero_stub`]s within reach of the title's code: where it is
/// and the bytes used.
#[cfg(windows)]
static STUBS: std::sync::Mutex<Option<(u64, u64)>> = std::sync::Mutex::new(None);
#[cfg(windows)]
const STUBS_LEN: u64 = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
#[cfg(windows)]
fn near(at: u64) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000u64)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            // SAFETY: reserves free memory at that address or fails.
            let got = unsafe {
                VirtualAlloc(place as *const _, STUBS_LEN as usize, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
            } as u64;
            (got != 0).then_some(got)
        })
}

/// Replaces the zeroing loop at `at`, whose bytes are `code`, by a jump to
/// [`clzero_stub`]: whether it did. No thread is ever inside the loop's
/// other instructions (the emulation does the whole loop, or stays at the
/// `clzero`), so the jump's five bytes may cover two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
#[cfg(windows)]
unsafe fn patch_clzero(at: u64, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    if (at & 15) + 5 > 16 {
        return false;
    }
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if stubs.is_none() {
        *stubs = near(at).map(|place| (place, 0));
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let stub = *place + *used;
    let (Some(body), Some(jump)) = (clzero_stub(at, stub, [x, y, z]), jump(at, stub)) else {
        return false;
    };
    if *used + body.len() as u64 > STUBS_LEN {
        return false;
    }
    // SAFETY: our own memory, which nothing runs until the jump is in place;
    // then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        if !patch(at, [a, b, c, d, e], jump) {
            return false;
        }
    }
    *used += (body.len() as u64).next_multiple_of(16);
    true
}

/// Replaces the bytes at `at`, which are `was`, by `new`, in one store that
/// other threads see whole (a thread that faulted on the old bytes finds the
/// new ones: [`Op::Replaced`]). False where they cross 16 aligned bytes,
/// another thread is replacing, or the page cannot be written.
///
/// # Safety
/// `at` is in code that stays mapped, and `new` does there what `was` does.
#[cfg(windows)]
unsafe fn patch<const N: usize>(at: u64, was: [u8; N], new: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release, SeqCst};
    if (at & 15) as usize + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    // One thread at a time, so that each gives the page back the protection
    // it found (shared with `jump_over`).
    if REPLACING.swap(true, Acquire) {
        return false;
    }
    let word = (at & !15) as *mut u128;
    let here = (at & 15) as usize..(at & 15) as usize + N;
    let mut old = 0;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of
    // mapped code, made writable for the store and given back its
    // protection; the processor has the instruction (asked above).
    let done = unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            false
        } else {
            let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
            let done = loop {
                let bytes = &now.to_le_bytes()[here.clone()];
                if bytes == new {
                    break true;
                }
                let Some(next) = (bytes == was).then(|| with_patch(now, at, &new)).flatten() else {
                    break false;
                };
                let there = std::arch::x86_64::cmpxchg16b(word, now, next, SeqCst, SeqCst);
                if there == now {
                    break true;
                }
                now = there;
            };
            VirtualProtect(word.cast(), 16, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
            done
        }
    };
    REPLACING.store(false, Release);
    done
}

/// Counts a place replaced, and logs the first of each kind.
#[cfg(windows)]
fn replaced(op: Op, at: u64) {
    PATCHED.fetch_add(1, Relaxed);
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            "console instruction: {name} replaced in the title's code (logged once)"
        );
    }
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]); that
/// needs them inside one aligned 8-byte word, as they are at seven addresses
/// of eight. One thread replaces at a time, so that each gives the page back
/// the protection it found. False where any of this cannot be had: the
/// instruction is as it was.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    let word = at & !7;
    let shift = 8 * (at - word);
    // `EB rel8`: the displacement counts from the jump's end.
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    if shift > 48 {
        return false;
    }
    if REPLACING.swap(true, std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let jump = (0xeb | u64::from(displacement as u8) << 8) << shift;
    let mask = 0xffff << shift;
    let mut old = 0;
    // SAFETY: an aligned word of code, made writable while it changes and
    // given its protection back; the store is atomic, so a thread running
    // the code sees the old instruction or the jump.
    let replaced = unsafe {
        let writable = VirtualProtect(word as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) != 0;
        if writable {
            let cell = AtomicU64::from_ptr(word as *mut u64);
            let _ = cell.fetch_update(Relaxed, Relaxed, |v| Some((v & !mask) | jump));
            VirtualProtect(word as *const _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 2);
        }
        writable
    };
    REPLACING.store(false, std::sync::atomic::Ordering::Release);
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bit-field rules of AMD's manual (EXTRQ, INSERTQ): length and index
    /// six bits each, a length of 0 meaning 64, the field moved to bit 0 and
    /// zero-extended (`extrq`), or put in place of the destination's
    /// (`insertq`).
    #[test]
    fn bit_fields_follow_the_manual() {
        let v = 0x1234_5678_9abc_def0;
        assert_eq!(extrq(v, 8, 4), 0xef);
        assert_eq!(extrq(v, 16, 48), 0x1234);
        assert_eq!(extrq(v, 1, 63), 0);
        assert_eq!(extrq(v, 0, 0), v, "length 0 is 64");
        assert_eq!(extrq(v, 64 + 8, 64 + 4), 0xef, "six bits each");
        assert_eq!(insertq(u64::MAX, 0, 8, 8), 0xffff_ffff_ffff_00ff);
        assert_eq!(insertq(0, 0xffff_abcd, 16, 48), 0xabcd_0000_0000_0000);
        assert_eq!(insertq(v, 0xffff_ffff_ffff_fff5, 4, 0), 0x1234_5678_9abc_def5);
        assert_eq!(insertq(v, 7, 0, 0), 7, "length 0 is 64");
        // The register forms' controls: bits 5:0 the length, 13:8 the index.
        assert_eq!(field_of(0x1008), (8, 16));
        assert_eq!(field_of(0xffff_ffff_ffff_ffff), (63, 63));
    }

    #[test]
    fn console_instructions_are_told() {
        let ip = 0x1000;
        let op = |bytes: &[u8]| {
            let d = classify(bytes, ip);
            (d.op, d.next - ip)
        };
        let field = |len, index| Field::Immediate { len, index };
        assert_eq!(op(&[0x66, 0x0f, 0x78, 0xc1, 0x08, 0x04]), (Some(Op::Extrq { dst: 1, field: field(8, 4) }), 6));
        assert_eq!(op(&[0x66, 0x0f, 0x79, 0xca]), (Some(Op::Extrq { dst: 1, field: Field::Register(2) }), 4));
        assert_eq!(op(&[0x66, 0x45, 0x0f, 0x79, 0xc1]), (Some(Op::Extrq { dst: 8, field: Field::Register(9) }), 5));
        assert_eq!(
            op(&[0xf2, 0x0f, 0x78, 0xca, 0x10, 0x08]),
            (Some(Op::Insertq { dst: 1, src: 2, field: field(16, 8) }), 6)
        );
        assert_eq!(op(&[0xf2, 0x0f, 0x79, 0xca]), (Some(Op::Insertq { dst: 1, src: 2, field: Field::Register(2) }), 4));
        assert_eq!(op(&[0x0f, 0x01, 0xfa, 0x90]), (Some(Op::Monitorx), 3));
        assert_eq!(op(&[0x0f, 0x01, 0xfb, 0x90]), (Some(Op::Mwaitx), 3));
        assert_eq!(op(&[0x0f, 0x01, 0xfd, 0x90]), (Some(Op::Rdpru), 3));
        let zero_loop = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4, 0xc3];
        assert_eq!(op(&zero_loop), (Some(Op::ZeroLoop { limit: 2 }), 12));
        // What this module writes over them runs again where a thread faulted.
        for replaced in [&[0x0f, 0x1f, 0x00][..], &[0xf3, 0x90, 0x90], &[0xe9, 1, 2, 3, 0]] {
            assert_eq!(op(replaced).0, Some(Op::Replaced));
        }
        // `ud2`, the title's own trap, is not this module's.
        assert_eq!(op(&[0x0f, 0x0b]).0, None);
    }

    #[test]
    fn replacements_stay_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(new.to_le_bytes(), [1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16]);
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(with_patch(word, 0x100e, &[0; 3]).is_none(), "crosses into the next sixteen");
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(), "against rax itself");
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
        assert_eq!(jump(0x1000, 0x1000), Some([0xe9, 0xfb, 0xff, 0xff, 0xff]));
    }

    /// A page of our own holding `code`, executable; freed when dropped.
    #[cfg(windows)]
    struct Code(*mut u8);

    #[cfg(windows)]
    impl Code {
        fn new(at: usize, code: &[u8]) -> Code {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
            // SAFETY: memory of our own, written inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
                assert!(!page.is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(at), code.len());
                Code(page)
            }
        }
        fn at(&self, offset: usize) -> u64 {
            self.0 as u64 + offset as u64
        }
    }

    #[cfg(windows)]
    impl Drop for Code {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: our own allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    /// `extrq` and `insertq` emulated against the processor's own where it
    /// has SSE4a (an AMD processor): the register forms on fields that fit
    /// in 64 bits (wider ones are undefined), and both immediate forms.
    #[cfg(windows)]
    #[test]
    fn sse4a_emulated_as_the_processor_does() {
        use std::arch::asm;
        use std::arch::x86_64::{__m128i, _mm_cvtsi128_si64, _mm_set_epi64x};
        let native = std::is_x86_feature_detected!("sse4a");
        if !native {
            println!("no SSE4a here: the emulation is checked against the manual's rules only");
        }
        // xmm0 the destination, xmm1 the source.
        let emulated = |code: &[u8], dst: u64, src: (u64, u64)| {
            let page = Code::new(0, code);
            // SAFETY: a context of our own, the instruction in our page.
            unsafe {
                let mut ctx: CONTEXT = std::mem::zeroed();
                ctx.Rip = page.at(0);
                let xmm = &mut ctx.Anonymous.FltSave.XmmRegisters;
                xmm[0] = M128A { Low: dst, High: 0x5555 };
                xmm[1] = M128A { Low: src.0, High: src.1 as i64 };
                assert_eq!(emulate(&mut ctx), -1);
                assert_eq!(ctx.Rip, page.at(code.len()));
                ctx.Anonymous.FltSave.XmmRegisters[0].Low
            }
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..2000 {
            let (dst, src) = (random(), random());
            let len = (random() % 64) as u8;
            let index = if len == 0 { 0 } else { (random() % u64::from(65 - len)) as u8 };
            let control = u64::from(len) | u64::from(index) << 8 | (random() & !0x3f3f);
            // extrq xmm0, xmm1 (control in xmm1's low quadword)
            let e = emulated(&[0x66, 0x0f, 0x79, 0xc1], dst, (control, random()));
            assert_eq!(e, extrq(dst, len, index));
            // insertq xmm0, xmm1 (control in xmm1's high quadword)
            let i = emulated(&[0xf2, 0x0f, 0x79, 0xc1], dst, (src, control));
            assert_eq!(i, insertq(dst, src, len, index));
            // The immediate forms.
            assert_eq!(emulated(&[0x66, 0x0f, 0x78, 0xc0, len, index], dst, (0, 0)), e);
            assert_eq!(emulated(&[0xf2, 0x0f, 0x78, 0xc1, len, index], dst, (src, 0)), i);
            if native {
                // SAFETY: the processor has SSE4a (asked above).
                let (he, hi) = unsafe {
                    let (mut a, mut b): (__m128i, __m128i) = (_mm_set_epi64x(0, dst as i64), _mm_set_epi64x(0, dst as i64));
                    // extrq xmm0, xmm1; insertq xmm0, xmm1 (as bytes: no assembler needs to know them)
                    asm!(".byte 0x66, 0x0f, 0x79, 0xc1", inout("xmm0") a, in("xmm1") _mm_set_epi64x(0, control as i64), options(pure, nomem, nostack));
                    asm!(".byte 0xf2, 0x0f, 0x79, 0xc1", inout("xmm0") b, in("xmm1") _mm_set_epi64x(control as i64, src as i64), options(pure, nomem, nostack));
                    (_mm_cvtsi128_si64(a) as u64, _mm_cvtsi128_si64(b) as u64)
                };
                assert_eq!((e, i), (he, hi), "dst {dst:#x} src {src:#x} len {len} index {index}");
            }
        }
    }

    /// `monitorx; mwaitx; ret`: each is replaced at its first fault and then
    /// runs; one over the end of its sixteen bytes is left alone.
    #[cfg(windows)]
    #[test]
    fn a_wait_faults_once() {
        let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
        let page = Code::new(6, &code);
        // SAFETY: our own page; `emulate` on a context of our own.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.0.add(46), code.len());
            let mut ctx: CONTEXT = std::mem::zeroed();
            for rip in [page.at(6), page.at(9), page.at(46)] {
                ctx.Rip = rip;
                assert_eq!(emulate(&mut ctx), -1);
                assert_eq!(ctx.Rip, rip + 3);
            }
            assert_eq!(std::slice::from_raw_parts(page.0.add(6), 7), [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
            assert_eq!(std::slice::from_raw_parts(page.0.add(46), 3), [0x0f, 0x01, 0xfa]);
            // A thread that faulted there before the replacement runs it.
            ctx.Rip = page.at(6);
            assert_eq!(emulate(&mut ctx), -1);
            assert_eq!(ctx.Rip, page.at(6));
            let run: extern "system" fn() = std::mem::transmute(page.0.add(6));
            run();
        }
    }

    /// The zeroing loop: emulated whole at its fault and replaced; then the
    /// stores zero the lines it names and no other byte, and RAX comes out as
    /// from the loop. Against RDX, RCX (the stub's scratch register) and R8.
    #[cfg(windows)]
    #[test]
    fn a_zero_loop_becomes_plain_stores() {
        for (cmp, by) in [([0x48, 0x39, 0xd0], 2), ([0x48, 0x39, 0xc8], 1), ([0x4c, 0x39, 0xc0], 8)] {
            // A function of (start in rcx, end in rdx): the start in rax, the
            // end in the compare's register, the loop at 16; returns rax.
            let mut code = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
            match by {
                1 => code.extend([0x48, 0x89, 0xd1]), // mov rcx, rdx
                8 => code.extend([0x49, 0x89, 0xd0]), // mov r8, rdx
                _ => {}
            }
            code.resize(16, 0x90);
            code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
            code.extend(cmp);
            code.extend([0x72, 0xf4, 0xc3]);
            let page = Code::new(0, &code);
            let mut block = vec![0xaau8; 64 * 8 + 64];
            let base = block.as_mut_ptr() as u64;
            let first = base.next_multiple_of(64);
            // SAFETY: our own page and block; `emulate` on a context of our own.
            unsafe {
                let mut ctx: CONTEXT = std::mem::zeroed();
                ctx.Rip = page.at(16);
                ctx.Rax = first;
                (ctx.Rdx, ctx.Rcx, ctx.R8) = (first + 128, first + 128, first + 128);
                assert_eq!(emulate(&mut ctx), -1);
                assert_eq!((ctx.Rip, ctx.Rax), (page.at(28), first + 128));
                assert_eq!(*page.0.add(16), 0xe9, "a jump");
                let run: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(page.0);
                let at = (first - base) as usize;
                // From inside a line to inside the third: whole lines.
                block.fill(0xaa);
                assert_eq!(run(first + 8, first + 130), first + 8 + 128);
                assert!(block[at..at + 128].iter().all(|&b| b == 0));
                assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
                // An end at the start: one line.
                block.fill(0xaa);
                assert_eq!(run(first, first), first + 64);
                assert!(block[at..at + 64].iter().all(|&b| b == 0) && block[at + 64] == 0xaa);
            }
        }
    }
}
