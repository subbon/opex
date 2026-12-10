//! Coalesces barriers before runs of LDS accesses executed by a single 32-lane half of a
//! console wave64 wavefront (`lds_batch::one_half`).
//!
//! A console wave64 program lowered to two host waves of 32 threads keeps console LDS ordering
//! by inserting a group barrier (`MEETING_MODE`) before ordered LDS accesses. Two accesses need a
//! meeting between them only if a lane in one half executes the first and a lane in the other half
//! executes the second (within one half, the single host wave32 executes them in program order).
//! Therefore, when consecutive LDS accesses in the same basic block (with no intervening barrier or
//! non-`Ds` LDS op) are proved to execute only on lanes of the same wave half, only the first
//! access in the run needs a meeting.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Program, Reg, Value};
use crate::structure::{Bool, Meets, Structured};

/// Returns `(mask_value, half)` when `inst` compares `v0` (thread X) with a small constant so
/// that every passing lane lies in one 32-lane half of its console wave (`0`: `0..31`, `1`: `32..63`).
fn compare_half(inst: &crate::ir::Inst, v0: Value, threads_x: u32) -> Option<(Value, u8)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let (is_cmpx, rest) = match inst.name().strip_prefix("v_cmpx_") {
        Some(r) => (true, r),
        None => (false, inst.name().strip_prefix("v_cmp_")?),
    };
    let (op, signed) = match rest.strip_suffix("_u32") {
        Some(op) => (op, false),
        None => (rest.strip_suffix("_i32")?, true),
    };
    if v.dpp.is_some() || v.sdwa.is_some() || v.neg != 0 || v.abs != 0 {
        return None;
    }
    if signed && threads_x > i32::MAX as u32 {
        return None;
    }
    let constant = |operand: &Operand| match *operand {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    };
    let thread = |operand: &Operand| matches!(*operand, Operand::Vector { reg: 0, .. }) && inst.read(Reg::V(0)) == Some(v0);
    let (cmp, k) = match v.src.as_slice() {
        [a, b, ..] if thread(b) => match (constant(a), op) {
            (Some(k), "gt") => ("lt", k),
            (Some(k), "lt") => ("gt", k),
            (Some(k), "ge") => ("le", k),
            (Some(k), "le") => ("ge", k),
            (Some(k), "eq") => ("eq", k),
            _ => return None,
        },
        [a, b, ..] if thread(a) => (op, constant(b)?),
        _ => return None,
    };
    let half = match cmp {
        "eq" if !signed || k <= i32::MAX as u32 => (k % 64 / 32) as u8,
        // `v0` is unsigned `0..threads_x`; `0..31` is always half 0 of wave 0 regardless of X width.
        "lt" if k <= 32 => 0,
        "le" if k <= 31 => 0,
        // Above 31 belongs exclusively to half 1 (`32..63`) only when wave 0 is the only X wave.
        "gt" if threads_x == 64 && (31..64).contains(&k) => 1,
        "ge" if threads_x == 64 && (32..64).contains(&k) => 1,
        _ => return None,
    };
    let low = if is_cmpx {
        inst.write(Reg::S(EXEC))?
    } else {
        let Some(Operand::Scalar { code, .. }) = v.dst else {
            return None;
        };
        inst.write(Reg::S(code))?
    };
    Some((low, half))
}

/// Returns the `(block, inst) -> half` map of LDS accesses proved to execute solely within one
/// 32-lane half (`0` or `1`) of a console wave64 compute workgroup whose X dimension is a multiple
/// of 64.
pub(super) fn one_half(p: &Program, st: &Structured, threads: [u32; 3]) -> HashMap<(usize, usize), u8> {
    let mut out = HashMap::new();
    if !p.wave64 || !threads[0].is_multiple_of(64) {
        return out;
    }
    let Some(&(_, v0)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)) else {
        return out;
    };
    let tests: Vec<(Bool, u8)> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|inst| {
            let (low, half) = compare_half(inst, v0, threads[0])?;
            let &bit = st.masks.get(&low)?;
            Some((bit, half))
        })
        .collect();
    if tests.is_empty() {
        return out;
    }
    let mut meets = Meets::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if !matches!(inst.fields, Fields::Ds { gds: false, .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            let mut runs = vec![(st.reach[b], true)];
            if let Some(g) = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten() {
                runs.push((g, true));
            }
            for &(bit, half) in &tests {
                let mut not = runs.clone();
                not.push((bit, false));
                if !st.bools.meet_seen(&not, &mut meets) {
                    out.insert((b, i), half);
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::one_half;
    use crate::ir;
    use crate::structure;

    #[test]
    fn consecutive_half0_lds_writes_are_tagged_to_half_zero() {
        // v_cmp_eq_u32 vcc, 0, v0; s_and_saveexec_b64 s[20:21], vcc;
        // ds_write_b32 v1, v2 offset:0; ds_write_b32 v1, v2 offset:4; s_endpgm
        let words: &[u32] = &[
            0x7C00_0000 | (0xC2 << 17) | 128,
            0xBE80_0000 | (20 << 16) | (0x24 << 8) | 106,
            0xD834_0000,
            0x0000_0201,
            0xD834_0004,
            0x0000_0201,
            0xBF81_0000,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 4).expect("ir build");
        let st = structure::structure(&p).expect("structured");
        let found = one_half(&p, &st, [128, 1, 1]);
        assert_eq!(found.get(&(0, 2)), Some(&0));
        assert_eq!(found.get(&(0, 3)), Some(&0));
    }
}
