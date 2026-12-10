//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1]).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 1 to 16 gives the nearest float by the
/// division-free two-scale product `x * hi + x * lo` (fused or unfused).
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 1..=16u32 {
        let n = 1u32 << w;
        let (hi, lo) = super::lower::norm_scales(w);
        for a in 0..n {
            let x = a as f32;
            let want = nearest(a, n - 1);
            let separated = x * hi + x * lo;
            assert_eq!(separated.to_bits(), want, "{w}-bit code {a}");
            assert_eq!(x.mul_add(lo, x * hi).to_bits(), want, "{w}-bit code {a} (fma lo)");
            assert_eq!(x.mul_add(hi, x * lo).to_bits(), want, "{w}-bit code {a} (fma hi)");
        }
    }
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// VOP2 with a VGPR for source 1.
    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1ff)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// VOP2 `op vdst, src0, vsrc1` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop2_rtz(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// f32 bit patterns for f16 conversion tests: a sweep of all of them, and per
    /// exponent and sign the mantissas at each bit edge (ties, denormal and overflow edges).
    fn f16_rtz_cases() -> Vec<u32> {
        let mut xs: Vec<u32> = (0..=u32::MAX).step_by(65_521).collect();
        for sign in [0, 0x8000_0000] {
            for e in 0..=255u32 {
                for j in 0..23 {
                    for m in [1u32 << j, (1 << j) - 1, (1 << j) | 1, 3 << j, 0x7F_FFFF >> j, 0x7F_FFFF ^ (1 << j)] {
                        xs.push(sign | e << 23 | (m & 0x7F_FFFF));
                    }
                }
            }
        }
        xs
    }

    /// Whether the default hardware adapter is NVIDIA's (PCI vendor 0x10DE).
    fn hardware_is_nvidia() -> bool {
        // SAFETY: plain DXGI calls with valid out pointers.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return false;
            };
            factory.EnumAdapters1(0).and_then(|a| a.GetDesc1()).is_ok_and(|d| d.VendorId == 0x10DE)
        }
    }

    /// `LARP_F16_RTZ_NATIVE`: the host's `legacyF32ToF16` gives the bits the bit path
    /// gives toward zero (`v_cvt_pkrtz_f16_f32`), on the hardware (and WARP), for every
    /// class of f32.
    #[test]
    fn f16_rtz_native_matches_the_bit_path() {
        let body = [vop2_rtz(0x02f, 0, vgpr(1), 2)];
        let cases: Vec<[u32; 4]> =
            f16_rtz_cases().chunks(2).map(|p| [p[0], *p.get(1).unwrap_or(&0), 0, 0]).collect();
        let bits = build_valu_cs(&body);
        let was = lower::set_test_f16_rtz_native(Some(true));
        let native = build_valu_cs(&body);
        lower::set_test_f16_rtz_native(was);
        assert_ne!(bits.dxil, native.dxil, "the switch changes nothing");
        // The switch only acts on NVIDIA (`host_nvidia`); another vendor's conversion may
        // round to nearest (D3D leaves it to the hardware), so only NVIDIA's hardware and
        // WARP are compared.
        let compared = |backend: &str| backend != "hardware" || hardware_is_nvidia();
        let mut want = std::collections::HashMap::new();
        run_cases(&bits, &cases, |backend, case, got| {
            want.insert((backend.to_owned(), case), got);
        });
        let mut bad: Vec<String> = Vec::new();
        run_cases(&native, &cases, |backend, case, got| {
            if !compared(backend) {
                return;
            }
            let w = want[&(backend.to_owned(), case)];
            for (half, x) in [(0, case[0]), (16, case[1])] {
                let (g, e) = (got >> half & 0xFFFF, w >> half & 0xFFFF);
                if g != e && bad.len() < 40 {
                    bad.push(format!("{backend}: {x:#010x} ({}) native {g:#06x} bits {e:#06x}", f32::from_bits(x)));
                }
            }
        });
        assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, 0, |_| {})
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(body: &[u32], heap: bool, threads: [u32; 3], wave64: bool, emitted: bool) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, 0, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, extra_uav.map(|d| (d, ResourceType::Uav)), 0, check)
    }

    /// The console program [`build_cs_full`] translates: user data in `s0..s4`, `body`, then
    /// every lane stores `v0`. `lds_bytes` of group memory.
    fn cs_native(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        extra: Option<(u32, ResourceType)>,
        lds_bytes: u32,
    ) -> NativeProgram {
        let lds = lds_bytes.div_ceil(512).max(u32::from(body.contains(&S_BARRIER))) << 15;
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1 | lds, // 5 user SGPRs: s0..s4
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some((table_offset_dwords, kind)) = extra {
            native.used.push(UsedResource { table_offset_dwords, kind, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1 | lds, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        native
    }

    /// A container with no parts, for translating a program built here.
    fn no_container() -> crate::dxbc::Container<'static> {
        crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra: Option<(u32, ResourceType)>,
        lds_bytes: u32,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let native = cs_native(body, heap, threads, wave64, extra, lds_bytes);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let shader = super::super::emit(&no_container(), &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        check(&l);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
            direct_constants: l.direct_constants,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some(480), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` (`view` says which), and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        view: TestView,
    }

    /// The view at [`Typed::slot`].
    #[derive(Clone, Copy)]
    enum TestView {
        /// An unordered view of 4 elements of the buffer from byte 64 (for
        /// stores; the translation reads a view the program picks from the
        /// heap and does not write as a shader resource).
        Store,
        /// A shader resource view of 4 elements of other memory whose first
        /// two dwords are these.
        Read([u32; 2]),
        /// A shader resource view of a one-row texture `width` wide at level
        /// 0, with `levels` levels, whose texel x holds x at every level (so a
        /// sample tells which texel it read).
        Texture { width: u32, levels: u16 },
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        run_and_read(host, shader, cases, typed, 1)
    }

    fn wave_hosts(width: u32) -> Vec<(String, Host)> {
        let mut hosts = Vec::new();
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).unwrap();
            for index in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(index) else { break };
                let desc = adapter.GetDesc1().unwrap();
                if desc.Flags & 2 != 0 { continue; }
                let mut device: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() { continue; }
                let device = device.unwrap();
                let mut caps = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
                if device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut caps).cast(), size_of_val(&caps) as u32).is_err()
                    || !caps.WaveOps.as_bool() || !(caps.WaveLaneCountMin..=caps.WaveLaneCountMax).contains(&width) { continue; }
                let end = desc.Description.iter().position(|&unit| unit == 0).unwrap_or(desc.Description.len());
                hosts.push((String::from_utf16_lossy(&desc.Description[..end]), Host { device }));
            }
        }
        hosts
    }

    fn run_words(host: &Host, shader: &HostShader, case: [u32; 4], words: usize) -> Result<Vec<u32>, String> {
        run_and_read(host, shader, &[case], None, words)
    }

    fn run_and_read(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>, words: usize) -> Result<Vec<u32>, String> {
        assert!((1..=1024).contains(&words));
        let bytes = 4 * words as u64;
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, bytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, bytes * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: words.max(64) as u32,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = Vec::new();
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.view {
                    TestView::Texture { width, levels } => {
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(width),
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: levels,
                            Format: t.format,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        };
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let mut tex: Option<ID3D12Resource> = None;
                        device
                            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                            .map_err(|e| e.to_string())?;
                        let tex = tex.ok_or("a texture")?;
                        for mip in 0..levels {
                            let width = (width >> mip).max(1);
                            let pitch = (4 * width).next_multiple_of(256);
                            let up = buffer(device, u64::from(pitch), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                            let mut q = std::ptr::null_mut();
                            up.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                            for x in 0..width {
                                q.cast::<f32>().add(x as usize).write(x as f32);
                            }
                            up.Unmap(0, None);
                            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: t.format,
                                    Width: width,
                                    Height: 1,
                                    Depth: 1,
                                    RowPitch: pitch,
                                },
                            };
                            let src = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: borrowed pointers the copy never releases.
                                pResource: std::mem::transmute_copy(&up),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            let dst = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: as above.
                                pResource: std::mem::transmute_copy(&tex),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip.into() },
                            };
                            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                            _source.push(up);
                        }
                        list.ResourceBarrier(&[transition(
                            &tex,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        )]);
                        device.CreateShaderResourceView(&tex, None, at);
                        _source.push(tex);
                    }
                    TestView::Store => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    TestView::Read(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source.push(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, bytes * i as u64, &target, 0, bytes);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), words * cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    #[test]
    fn fused_half_multiply_add_rounds_once() {
        // Two independent lanes per row. Each expected result is rounded
        // directly from the exact product plus addend, with both MODE settings.
        let cases: [([u32; 3], u32, u32); 8] = [
            ([0x3802_3e00, 0x4100_3c01, 0x0001_8001], 0x3d03_3e01, 0x3d02_3e01),
            ([0x2014_be00, 0x2bd9_3c01, 0x3c00_0001], 0x3c01_be01, 0x3c00_be01),
            ([0x0001_4450, 0x3800_40e0, 0x0001_8002], 0x0002_4941, 0x0001_4941),
            ([0x7bff_3e00, 0x3c01_3c01, 0], 0x7c00_3e02, 0x7bff_3e01),
            ([0x7c00_8000, 0xbc00_3c00, 0x0000_8000], 0xfc00_8000, 0xfc00_8000),
            ([0x0001_3c00, 0x0001_3c00, 0xbc00_8001], 0xbc00_3c00, 0xbbff_3bff),
            ([0x3c00_3c00, 0x3c00_3c00, 0xbc00_0000], 0x0000_3c00, 0x0000_3c00),
            ([0x7c00_7c00, 0x0000_3c00, 0x3c00_fc00], 0x7e00_7e00, 0x7e00_7e00),
        ];
        let sources = u32::from(vgpr(1)) | (u32::from(vgpr(2)) << 9) | (u32::from(vgpr(3)) << 18);
        let fma = [(0x35 << 26) | (0x34b << 16), sources];
        let fmac = [(0x36 << 25) | (2 << 9) | u32::from(vgpr(1))];
        // op_sel_hi selects the upper half of all three packed operands.
        let packed = [(0x33 << 26) | (0x0e << 16) | (1 << 14), sources | (3 << 27)];
        for mode in [0, 3] {
            let inputs: Vec<_> = cases
                .iter()
                .flat_map(|&([a, b, c], nearest, trunc)| {
                    let pair = [a, b, c, if mode == 0 { nearest } else { trunc }];
                    [pair, pair.map(|v| v.rotate_left(16))]
                })
                .collect();
            for wave64 in [false, true] {
                for (name, op, both) in [
                    ("v_fma_f16", fma.as_slice(), false),
                    ("v_fmac_f16", fmac.as_slice(), false),
                    ("v_pk_fma_f16", packed.as_slice(), true),
                ] {
                    // s_round_mode sets MODE[3:2]. v0 holds the accumulator
                    // and the upper half that a scalar operation must preserve.
                    let mut body = vec![0xbfa4_0000 | (mode << 2), vop1(1, 0, vgpr(3))];
                    body.extend_from_slice(op);
                    let shader = build_cs_with(&body, false, [1, 1, 1], wave64, false);
                    run_cases(&shader, &inputs, |backend, [a, b, c, want], got| {
                        let want = if both { want } else { (c & 0xffff_0000) | (want & 0xffff) };
                        for shift in [0, 16] {
                            let actual = (got >> shift) as u16;
                            let expected = (want >> shift) as u16;
                            let matches = actual == expected
                                || (expected == 0x7e00 && actual & 0x7fff > 0x7c00);
                            assert!(
                                matches,
                                "{backend} {name} wave64={wave64} mode={mode} {a:08x} * {b:08x} + {c:08x}: {got:08x}, expected {want:08x}"
                            );
                        }
                    });
                }
            }
        }
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, view) in [
                    ("stored", 1u32, store, stores[k], TestView::Store),
                    ("loaded", 2, load, loads[k], TestView::Read(data)),
                ] {
                    let typed = Typed { slot, format, stride, view };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A point sample through an immediate sampler whose truncation bit is clear reads the
    /// texel the console's does (rounded to a 1/64 grid of a texel, ties to even, then
    /// truncated): at u = n * (1 / w), the corners the title's shadow min/max mips read (the
    /// host read n - 1 there for most n on NVIDIA), and 1/256 and 1/64 of a texel below each
    /// edge (texel n and n - 1; any truncating host, WARP too, reads n - 1 at the first without
    /// the move). Each at the level the host reads: named, with the sampler's bias, within the
    /// sampler's levels, and within a view of fewer levels.
    #[test]
    fn point_samples_on_a_texel_edge_read_the_texel_after_it() {
        // A 1D row in a 2D texture. Its mips have widths 80, 40 and 20.
        let typed = Typed {
            slot: 1,
            format: DXGI_FORMAT_R32_FLOAT,
            stride: 0,
            view: TestView::Texture { width: 80, levels: 3 },
        };
        let mut wrong = Vec::new();
        // (named LOD, bias in 1/256 units, minimum mip, maximum mip, expected mip).
        for (lod, bias, min_mip, max_mip, mip) in [
            (0.0f32, 0, 0, 2, 0),
            (2.0, 0, 0, 2, 2),
            (0.5, 0, 0, 2, 1),
            (0.0, 512, 0, 2, 2),
            (0.0, 0, 2, 2, 2),
            (2.0, 0, 0, 1, 1),
            (8.0, 0, 0, 12, 2),
        ] {
            // Load the image from the heap, then sample at (v1, v2), level v3,
            // through an immediate clamp sampler with point filters.
            let mut body = vec![s_mov_b32(7, 0x80)];
            body.extend([0x3D << 26 | 0x03 << 18 | 12 << 6 | 6 >> 1, 3 << 25]);
            for (reg, word) in [(20, 0x92), (21, min_mip << 8 | max_mip << 20), (22, 1 << 26 | bias)] {
                body.extend([s_mov_b32(reg, 0xFF), word]);
            }
            body.push(s_mov_b32(23, 0x80));
            body.extend([0xF090_0108, 1 | 3 << 16 | 5 << 21]);
            let shader = build_cs_full(&body, true, [1, 1, 1], false, true, None, 0, |_| {});

            let width = (80 >> mip) as u32;
            let w = width as f32;
            let case = |u: f32| [u.to_bits(), 0.5f32.to_bits(), lod.to_bits(), 32];
            let cases: Vec<_> = (0..width)
                .map(|n| case(n as f32 * (1.0 / w)))
                .chain((1..width).flat_map(|n| {
                    [case((n as f32 - 1.0 / 256.0) / w), case((n as f32 - 1.0 / 64.0) / w)]
                }))
                .collect();
            run_cases_with(&shader, &cases, Some(typed), |backend, [u, ..], got| {
                let u = f32::from_bits(u);
                let scaled = f64::from(u) * f64::from(width);
                let texel = ((scaled * 64.0).round_ties_even() / 64.0).floor() as f32;
                if got != texel.to_bits() {
                    wrong.push(format!("{backend}: lod={lod} bias={bias}/256 range={min_mip}..{max_mip} mip={mip} u={u}: read {}, expected {texel}", f32::from_bits(got)));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    mod host_float_tests {
        use super::*;

        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }

        fn with_float_bits<R>(bits: u32, f: impl FnOnce() -> R) -> R {
            let prev = crate::emit::lower::set_test_host_float_bits(Some(bits));
            let _guard = ResetFloatBits(prev);
            f()
        }

        const fn vop2(op: u32, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
            (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32 & 0x1FF)
        }

        const fn v_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
            [vop1(0x01, vdst, 0xFF), lit]
        }

        const fn vop3_med3(vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | (0x157 << 16) | (vdst as u32),
                ((src2 as u32) << 18) | ((src1 as u32) << 9) | (src0 as u32),
            ]
        }

        fn eval_shader(bits: u32, body: &[u32], cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let shader = with_float_bits(bits, || build_valu_cs(body));
            let mut by_backend: Vec<(&'static str, Vec<u32>)> = Vec::new();
            run_cases(&shader, cases, |label, _, got| {
                let static_label: &'static str = match label {
                    "hardware" => "hardware",
                    "warp" => "warp",
                    other => panic!("unexpected backend {other}"),
                };
                if let Some((_, vec)) = by_backend.iter_mut().find(|(l, _)| *l == static_label) {
                    vec.push(got);
                } else {
                    let mut vec = Vec::with_capacity(cases.len());
                    vec.push(got);
                    by_backend.push((static_label, vec));
                }
            });
            by_backend
        }

        const EDGE_F32: [u32; 13] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3F80_0000, // 1.0
            0xBF80_0000, // -1.0
            0x3F00_0000, // 0.5
            0x4000_0000, // 2.0
            f32::MIN_POSITIVE.to_bits(),
            0x0000_0001, // +subnormal
            0x8000_0001, // -subnormal
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7FC0_0000, // +qNaN
            0xFFC0_0001, // -qNaN
        ];

        fn bits_match_nan_aware(got: u32, want: u32) -> bool {
            if f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan() {
                true
            } else {
                got == want
            }
        }

        #[test]
        fn bitmask_isolates_each_fast_path_in_emitted_dxil() {
            // 1. FMax/FMin: only bit 0 changes emitted DXIL.
            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let dxil_0 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let dxil_1 = with_float_bits(1, || build_valu_cs(&max_body).dxil);
            let dxil_2 = with_float_bits(2, || build_valu_cs(&max_body).dxil);
            let dxil_4 = with_float_bits(4, || build_valu_cs(&max_body).dxil);
            assert_ne!(dxil_0, dxil_1, "bit 0 must affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_2, "bit 1 must not affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_4, "bit 2 must not affect v_max_f32 lowering");

            // 2. legacy_mul (dynamic): bit 1 only optimizes constant factors; two dynamic operands stay unchanged.
            let mul_body = [vop2(0x07, 0, 2, vgpr(1))];
            let m0 = with_float_bits(0, || build_valu_cs(&mul_body).dxil);
            let m1 = with_float_bits(1, || build_valu_cs(&mul_body).dxil);
            let m2 = with_float_bits(2, || build_valu_cs(&mul_body).dxil);
            let m4 = with_float_bits(4, || build_valu_cs(&mul_body).dxil);
            assert_eq!(m0, m1, "bit 0 must not affect v_mul_legacy_f32 lowering");
            assert_eq!(m0, m2, "bit 1 must leave dynamic v_mul_legacy_f32 unchanged");
            assert_eq!(m0, m4, "bit 2 must not affect v_mul_legacy_f32 lowering");

            // 3. legacy_mul with inline normal constant vs subnormal literal:
            // normal constant skips its own zero check; subnormal literal must NOT.
            let sub_const_body = [vop2(0x07, 0, 1, 0xFF), 0x0000_0001];
            let norm_const_body = [vop2(0x07, 0, 1, 244)]; // 2.0 inline float
            let sub_dxil = with_float_bits(2, || build_valu_cs(&sub_const_body).dxil);
            let norm_base = with_float_bits(0, || build_valu_cs(&norm_const_body).dxil);
            let norm_dxil = with_float_bits(2, || build_valu_cs(&norm_const_body).dxil);
            assert_ne!(sub_dxil, norm_dxil, "subnormal constant must not use normal-constant shortcut");
            assert!(norm_dxil.len() <= norm_base.len(), "bit 1 constant shortcut must not bloat DXIL");

            // 4. med3 with two non-NaN inline constants in all 3 permutations: only bit 2 changes emitted DXIL.
            for perm in [
                [vgpr(1), 128u16, 242u16], // (v, 0.0, 1.0)
                [128u16, vgpr(1), 242u16], // (0.0, v, 1.0)
                [128u16, 242u16, vgpr(1)], // (0.0, 1.0, v)
            ] {
                let med_body = vop3_med3(0, perm[0], perm[1], perm[2]);
                let d0 = with_float_bits(0, || build_valu_cs(&med_body).dxil);
                let d1 = with_float_bits(1, || build_valu_cs(&med_body).dxil);
                let d2 = with_float_bits(2, || build_valu_cs(&med_body).dxil);
                let d4 = with_float_bits(4, || build_valu_cs(&med_body).dxil);
                assert_eq!(d0, d1, "bit 0 must not affect med3 lowering");
                assert_eq!(d0, d2, "bit 1 must not affect med3 lowering");
                assert_ne!(d0, d4, "bit 2 must affect two-constant med3 lowering");
            }

            // 5. med3 with a NaN constant or 3 dynamic operands stays byte-identical under bit 2.
            let mut nan_med = v_mov_lit(2, 0x7FC0_0000).to_vec();
            nan_med.extend_from_slice(&v_mov_lit(3, 1.0f32.to_bits()));
            nan_med.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&nan_med).dxil),
                with_float_bits(4, || build_valu_cs(&nan_med).dxil),
                "NaN constant in med3 must fall back to baseline lowering"
            );
            let dyn_med = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&dyn_med).dxil),
                with_float_bits(4, || build_valu_cs(&dyn_med).dxil),
                "dynamic med3 must fall back to baseline lowering"
            );
        }

        #[test]
        fn fmax_fmin_bit0_matches_baseline_across_edge_cases() {
            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            for (op, name) in [(0x10u32, "v_max_f32"), (0x0F, "v_min_f32")] {
                let body = [vop2(op, 0, 2, vgpr(1))];
                let base = eval_shader(0, &body, &cases);
                let fast = eval_shader(1, &body, &cases);
                for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                    assert_eq!(label_b, label_f);
                    for (idx, (&[a, b, ..], (&g0, &g1))) in cases.iter().zip(b_res.iter().zip(f_res.iter())).enumerate() {
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *label_f == "warp" {
                            // DXIL FMax/FMin leaves +0 vs -0 sign unspecified when both inputs are zero;
                            // verify both results are zero.
                            assert_eq!(g1 & 0x7FFF_FFFF, 0, "warp {name} case {idx} ({a:#010x}, {b:#010x}): got {g1:#010x}");
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{label_f} {name} mismatch at ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn legacy_mul_bit1_matches_baseline_across_edge_cases_and_constants() {
            let mut pair_cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    pair_cases.push([a, b, 0, 0]);
                }
            }
            let dyn_body = [vop2(0x07, 0, 2, vgpr(1))];
            let base = eval_shader(0, &dyn_body, &pair_cases);
            let fast = eval_shader(2, &dyn_body, &pair_cases);
            for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                assert_eq!(label_b, label_f);
                for (&[a, b, ..], (&g0, &g1)) in pair_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                    assert!(
                        bits_match_nan_aware(g1, g0),
                        "{label_f} dynamic legacy_mul ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                    );
                }
            }

            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            for (cname, cbits) in [
                ("normal +2.0", 2.0f32.to_bits()),
                ("normal -0.5", (-0.5f32).to_bits()),
                ("subnormal", 0x0000_0001),
                ("zero", 0.0f32.to_bits()),
                ("inf", f32::INFINITY.to_bits()),
                ("qNaN", 0x7FC0_0000),
            ] {
                let body = [vop2(0x07, 0, 1, 0xFF), cbits];
                let base_c = eval_shader(0, &body, &single_cases);
                let fast_c = eval_shader(2, &body, &single_cases);
                for ((_, b_res), (label_f, f_res)) in base_c.iter().zip(fast_c.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        assert!(
                            bits_match_nan_aware(g1, g0),
                            "{label_f} const({cname}) legacy_mul ({a:#010x}): fast={g1:#010x}, base={g0:#010x}"
                        );
                    }
                }
            }
        }

        #[test]
        fn med3_bit2_matches_baseline_for_all_permutations_and_edge_cases() {
            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            let configs: [(&str, u32, u32, [u32; 2]); 5] = [
                ("perm0 (v, 0, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, vgpr(1), 128, 242)),
                ("perm1 (0, v, 1)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, vgpr(1), 242)),
                ("perm2 (0, 1, v)", 0.0f32.to_bits(), 1.0f32.to_bits(), vop3_med3(0, 128, 242, vgpr(1))),
                ("reversed (v, 1, -1)", 1.0f32.to_bits(), (-1.0f32).to_bits(), vop3_med3(0, vgpr(1), 242, 243)),
                ("signed zeros (v, -0, +0)", 0x8000_0000, 0x0000_0000, vop3_med3(0, vgpr(1), 240, 128)),
            ];
            for (label, c1, c2, body) in configs {
                // For the signed-zeros check use v_mov_lit(-0.0) + inline +0.0 (`128`);
                // for the first four inline-constant configs, emit `vop3_med3` directly.
                let body_vec: Vec<u32> = if c1 == 0x8000_0000 {
                    let mut v = v_mov_lit(2, 0x8000_0000).to_vec();
                    v.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), 128));
                    v
                } else {
                    body.to_vec()
                };
                let base = eval_shader(0, &body_vec, &single_cases);
                let fast = eval_shader(4, &body_vec, &single_cases);
                let lo_bits = if f32::from_bits(c1).total_cmp(&f32::from_bits(c2)).is_le() { c1 } else { c2 };
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, ..], (&g0, &g1)) in single_cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        if f32::from_bits(a).is_nan() {
                            if (lo_bits & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0 && *backend == "warp" {
                                assert_eq!(g1 & 0x7FFF_FFFF, 0, "warp med3 {label} NaN input {a:#010x}: got {g1:#010x}");
                            } else {
                                // For med3(NaN, lo, hi), clamp yields lo (the non-NaN minimum), matching RDNA2.
                                assert_eq!(
                                    g1, lo_bits,
                                    "{backend} med3 {label} NaN input {a:#010x}: expected lo={lo_bits:#010x}, got {g1:#010x}"
                                );
                            }
                        } else if (g0 & 0x7FFF_FFFF) == 0
                            && (g1 & 0x7FFF_FFFF) == 0
                            && (*backend == "warp" || ((c1 & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0))
                        {
                            // WARP's DXIL FMax/FMin and raw hardware FMin(FMax)/FMax(FMin) on (-0.0, +0.0)
                            // may differ in zero sign.
                        } else {
                            assert_eq!(
                                g1, g0,
                                "{backend} med3 {label} input {a:#010x}: fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn all_bitmask_combinations_match_baseline_on_combined_shader() {
            // Exercises v_max_f32, v_min_f32, v_mul_legacy_f32, and med3(x, -1.0, 1.0) together.
            let body = [
                vop2(0x10, 5, 2, vgpr(1)), // v5 = max(v1, v2)
                vop2(0x0F, 6, 2, vgpr(1)), // v6 = min(v1, v2)
                vop2(0x07, 7, 6, vgpr(5)), // v7 = legacy_mul(v5, v6)
                vop3_med3(0, vgpr(7), 243, 242)[0], // v0 = med3(v7, -1.0, 1.0)
                vop3_med3(0, vgpr(7), 243, 242)[1],
            ];

            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            let base = eval_shader(0, &body, &cases);
            for mask in 1..=7u32 {
                let fast = eval_shader(mask, &body, &cases);
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, b, ..], (&g0, &g1)) in cases.iter().zip(b_res.iter().zip(f_res.iter())) {
                        // When bit 2 is set and v7 is NaN, clamp produces -1.0 while baseline returns min = -1.0 too;
                        // if WARP leaves +/-0 sign unspecified under bit 0, check magnitude for all-zero pairs.
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *backend == "warp" && (mask & 1 != 0) {
                            assert_eq!(g1 & 0x7FFF_FFFF, 0);
                        } else if f32::from_bits(g0).is_nan() && (mask & 4 != 0) {
                            assert_eq!(g1, (-1.0f32).to_bits());
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{backend} combined mask={mask} ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn wave32_non_nvidia_keeps_host_float_disabled_while_nvidia_enables_it() {
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, false), 0);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, true), 0b111);
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b101, true), 0b101);

            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let prev_wave = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
            let base_w32 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let non_nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, false),
                || build_valu_cs(&max_body).dxil,
            );
            let nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, true),
                || build_valu_cs(&max_body).dxil,
            );
            crate::emit::lower::TEST_HOST_WAVE32.set(prev_wave);

            assert_eq!(base_w32, non_nv_w32, "wave32 non-NVIDIA must match baseline DXIL");
            assert_ne!(base_w32, nv_w32, "wave32 NVIDIA with LARP_HOST_FLOAT must emit optimized DXIL");
        }
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOPP `s_barrier`.
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    #[test]
    fn execz_scalar_and_group_barrier_readback() {
        let _lock = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for width in [32, 64] {
            let hosts = wave_hosts(width);
            if hosts.is_empty() {
                eprintln!("EXECZ readback requires a D3D12 adapter supporting wave{width}; none found, skipped");
                continue;
            }
            let previous = lower::TEST_HOST_WAVE32.replace(Some(width == 32));
            for (adapter, host) in hosts {
                for selected in [0, 32, 64, 255] {
                    let compare = if selected == 255 { 0x7d84_00c1 } else { v_cmp_eq_v0(selected) };
                    let mut words = vec![s_mov_b32(16, 129), compare, s_and_saveexec_vcc64(20), s_cbranch_execz(1),
                        s_mov_b32(16, 130), s_or_exec64(20), vop1(1, 5, 16), 0x340c_0082];
                    let mut store = mubuf(0x1c, 5, 6, 8, false, 4);
                    store[0] |= 1 << 12;
                    words.extend(store);
                    let shader = build_cs_with(&words, false, [128, 1, 1], true, true);
                    let result = run_words(&host, &shader, [0; 4], 129).unwrap();
                    for lane in 0..128 { assert_eq!(result[lane+1], if lane as u32 / 64 == selected / 64 {2} else {1}, "{adapter} {width} selected {selected} lane {lane}"); }
                }
                let mut body = vec![0x340c_0082, 0x3a0e_00c0, 0x340e_0e82, 0xd834_0000, 0x0000_0006, 0x360a_0081, 0x7d84_0a80,
                    s_and_saveexec_vcc64(20), s_cbranch_execz(1), S_BARRIER, s_or_exec64(20), 0xd8d8_0000, 0x0500_0007, 0xbf8c_c07f];
                let mut store = mubuf(0x1c, 5, 6, 8, false, 4);
                store[0] |= 1 << 12;
                body.extend(store);
                let shader = build_cs_with(&body, false, [128,1,1], true, true);
                let result = run_words(&host, &shader, [0;4], 129).unwrap();
                for lane in 0..128 { assert_eq!(result[lane+1], (lane ^ 64) as u32, "{adapter} {width} lane {lane}"); }
                eprintln!("EXECZ scalar and group barrier readbacks passed: {adapter}, wave{width} target");
            }
            lower::TEST_HOST_WAVE32.set(previous);
        }
    }

    /// A loop each lane leaves on its own. It reads a dword of group memory and adds to another
    /// one. The first round skips the loop's head, and a lane leaves when the dword it
    /// read is below the one its add found.
    fn slot_ring_loop() -> Vec<u32> {
        let mut body = vec![
            vop1(0x001, 5, 128), // v_mov_b32 v5, 0
            0xBE8E_047E,         // s_mov_b64 s[14:15], exec
            0xBE8C_047E,         // s_mov_b64 s[12:13], exec
            0xBF82_0001,         // s_branch past the head
            0x87FE_0C00,         // head: s_and_b64 exec, s[0:1], s[12:13]
        ];
        body.extend([0xD8D8_0014, 0x0600_0005]); // ds_read_b32 v6, v5 offset:20
        body.extend([0xD880_0040, 0x0700_0005]); // ds_add_rtn_u32 v7, v5, v0 offset:64
        let below = 0x7C00_0000 | 0xC1 << 17 | 7 << 9 | vgpr(6) as u32;
        body.extend([
            0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
            below,                   // v_cmp_lt_u32 vcc, v6, v7
            s_and_saveexec_vcc64(0), // s_and_saveexec_b64 s[0:1], vcc
            0x8A8C_7E0C,             // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF85_FFF6,             // s_cbranch_scc1 head
            0xBEFE_040E,             // s_mov_b64 exec, s[14:15]
        ]);
        body
    }

    /// [`slot_ring_loop`] in a group of 64 lanes with 68 bytes of group memory. With `emitted`,
    /// `emit` builds it and tries its forms. Without, it is lowered once.
    fn slot_ring(emitted: bool) -> HostShader {
        let body = slot_ring_loop();
        build_cs_full(&body, false, [64, 1, 1], true, emitted, None, 68, |_| {})
    }

    /// [`slot_ring_loop`] in a group of one console wave on a host of 32-lane waves. Lowered once
    /// as two host waves, the loop keeps a barrier for each access inside it. `emit` takes the
    /// program as lane pairs instead, so the group is one host wave and makes no LDS meeting.
    #[test]
    fn group_memory_in_a_loop_each_lane_leaves_on_its_own_takes_lane_pairs() {
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        lower::take_loop_barriers();
        let split = slot_ring(false);
        let kept = lower::take_loop_barriers();
        let paired = slot_ring(true);
        lower::TEST_HOST_WAVE32.set(was);
        let meetings = split.lds_meetings;
        assert!(kept, "split meetings {meetings:?}");
        assert!(meetings[0] > 0, "split meetings {meetings:?}");
        assert_eq!(paired.lds_meetings, [0, 0]);
    }

    /// A loop each lane leaves on its own whose test counts the lanes still going around below
    /// each lane (`v_mbcnt` of `exec`). The lowest of them leaves each round, so console lanes
    /// 0..31 are gone after 32 rounds and lanes 32..63 go around 32 more.
    fn rank_loop() -> Vec<u32> {
        let mut body = vec![
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBF82_0001, // s_branch past the head
            0x87FE_0C00, // head: s_and_b64 exec, s[0:1], s[12:13]
        ];
        body.extend([0xD765_0008, 126 | 128 << 9]); // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
        body.extend([0xD766_0008, 127 | 264 << 9]); // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
        let first = 0x7C00_0000 | 0xC2 << 17 | 8 << 9 | 128;
        body.extend([
            first,                   // v_cmp_eq_u32 vcc, 0, v8
            s_and_saveexec_vcc64(0), // s_and_saveexec_b64 s[0:1], vcc
            0x8A8C_7E0C,             // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF85_FFF7,             // s_cbranch_scc1 head
            0xBEFE_040E,             // s_mov_b64 exec, s[14:15]
        ]);
        body
    }

    /// [`rank_loop`] in a group of one console wave on a host of 32-lane waves. Lowered once as
    /// two host waves, the halves exchange their lane masks in the loop's test behind a group
    /// barrier. `emit` takes the program as lane pairs instead.
    #[test]
    fn a_lane_count_in_a_loop_each_lane_leaves_on_its_own_takes_lane_pairs() {
        let body = rank_loop();
        let threads = [64, 1, 1];
        let was = lower::TEST_HOST_WAVE32.replace(Some(true));
        lower::take_loop_barriers();
        build_cs_full(&body, false, threads, true, false, None, 0, |l| {
            assert_eq!(l.wave_size, Some(32))
        });
        let kept = lower::take_loop_barriers();
        let emitted = build_cs_full(&body, false, threads, true, true, None, 0, |_| {});
        lower::TEST_HOST_WAVE32.set(was);
        let native = cs_native(&body, false, threads, true, None, 0);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (paired, wave) =
            super::super::lane_pairs(&no_container(), &native, &p).expect("lane pairs");
        assert!(kept);
        assert_eq!(wave, Some(32));
        assert_eq!(emitted.dxil, paired.dxil);
    }

    /// [`execz_scalar_and_group_barrier_readback`] helper note:
    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of one wave: the console wave is the
    /// host's, the skip is taken wave-wide.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves in a group of one wave: the console wave is
    /// the host's, the skip is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// The same joins in groups of several console waves (four of 32 lanes, on either host;
    /// two of 64 on a wave64 host): each wave would take the skip on its own, so it is not
    /// taken wave-wide. Each lane keeps its own descriptor (non-uniform), nothing is asked of
    /// the retry, and the program is still translated.
    #[test]
    fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
        for (body, threads, wave64, host_wave32) in [
            (per_lane_skip(), 128, false, true),
            (per_lane_skip(), 128, false, false),
            (per_lane_skip64(), 128, true, false),
        ] {
            let (handles, widened) = translated(&body, threads, wave64, host_wave32);
            let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
            assert_eq!(widened, 0, "{case}: {handles:?}");
            assert!(all_non_uniform(&handles), "{case}: {handles:?}");
        }
    }

    /// [`per_lane_skip`] with a group barrier (`s_barrier`) in the skipped region, in a group of
    /// four waves: taking the skip wave-wide would leave the barrier to the waves with a lane
    /// in the region, and the group would wait for the others forever. Not widened: each
    /// lane's own descriptor, non-uniform, and still a translation.
    #[test]
    fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([S_BARRIER, s_or_exec(20)]);
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&body, 128, false, host_wave32);
            assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
            assert!(all_non_uniform(&handles), "wave32 host {host_wave32}: {handles:?}");
        }
    }

    /// A panic inside [`lower::with_split_joins`] (caught, as a compile worker does) leaves the
    /// setting it found: the next program on the thread is widened again, and inside an outer
    /// `with_split_joins` it stays per-lane.
    #[test]
    fn a_panic_inside_with_split_joins_restores_the_setting_before() {
        let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
        lower::with_split_joins(|| {
            let caught = std::panic::catch_unwind(|| lower::with_split_joins(|| panic!("a lowering that panics")));
            assert!(caught.is_err());
            let (handles, widened) = handles_of(&per_lane_skip());
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        });
    }

    /// A console mesh program of one wave of 32 lanes with a raw buffer view in its table (user
    /// data 0, so `s8` after the 8 system SGPRs: [`HwStage::user_sgpr`]): `s[12:15]` holds the
    /// view's descriptor, the lane's number is in `v0`, then `body` runs and every lane stores
    /// `v0` through `s[12:15]`. It exports nothing. Translated as `emit` does, and validated
    /// where `dxil.dll` is. The heap handles it made.
    fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let handles = mesh_translated(body).1;
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// [`mesh_handles_of`]'s program, translated, and the heap handles it made.
    fn mesh_translated(body: &[u32]) -> (HostShader, Vec<(bool, bool)>) {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        assert_eq!(super::super::WIDENED.get(), 0, "a mesh program is not widened");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        (shader, handles)
    }

    /// [`per_lane_skip`] in a mesh program (the descriptor `s[12:15]`, loaded again in the
    /// region from the table at `s[8:9]`): only compute programs take a skip wave-wide, so each
    /// lane keeps its own descriptor (non-uniform) and the mesh program still translates.
    #[test]
    fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(12, 8));
        body.push(s_or_exec(20));
        let handles = mesh_handles_of(&body);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The control for [`a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform`]:
    /// the same mesh program without the skip makes a uniform handle.
    #[test]
    fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
        let handles = mesh_handles_of(&[]);
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// SMEM `op s[dst..], s[base:base+1], offset` with SGPR `soffset` (125: none).
    const fn smem(op: u8, dst: u8, base: u8, offset: u32, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | (op as u32) << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25 | (offset & 0x1F_FFFF)]
    }
    const S_LOAD_DWORDX4: u8 = 0x02;
    const S_BUFFER_LOAD_DWORD: u8 = 0x08;
    const S_BUFFER_LOAD_DWORDX4: u8 = 0x0A;
    const NO_SOFFSET: u8 = 125;

    /// [`build_cs_full`] (through `emit`) with a constant view at entry 1 of the table: the
    /// translation and how many heap handles it made (the stored-to view's is one).
    fn constants_cs(body: &[u32]) -> (HostShader, usize) {
        let shader = build_cs_full(body, false, [1, 1, 1], false, true, Some((8, ResourceType::Cbv)), 0, |_| {});
        (shader, super::super::shader::HEAP_HANDLES.with(|h| h.take()).len())
    }

    /// The root signature dwords of `s`'s bindings, as `larp-gpu`'s host pipeline lays them
    /// out (a root UAV taken as two).
    fn root_dwords(s: &HostShader) -> u32 {
        let srvs: u32 = s.root_srvs.iter().map(|&r| if r == super::super::SLOT_TABLES { 1 } else { 2 }).sum();
        s.user_data_dwords() + srvs + 2 * (s.root_cbvs.len() + s.root_uavs.len()) as u32
    }

    /// A table's constant view read only at offsets fixed in the code is read through a root
    /// SRV of its own at byte 0: no heap handle (no list word) is made for it.
    #[test]
    fn a_constant_view_read_at_fixed_offsets_is_a_root_srv_of_its_own() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        // s[12:15] = entry 1's descriptor; s[16:19] = its bytes 16..32; v0 = s17.
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(
            shader.direct_constants,
            [DirectConstant { root_slot: SLOT_DIRECT_BASE, table_param: 1, entry: 1, end: 32 }]
        );
        assert!(shader.root_srvs.contains(&SLOT_DIRECT_BASE), "{:?}", shader.root_srvs);
        assert_eq!(handles, 1, "the stored-to view's heap handle alone");
        // Read through the lists, as a replacement's interface has it.
        let (lists, handles) = lower::with_lists(|| constants_cs(&body));
        assert!(lists.direct_constants.is_empty() && !lists.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
        // The quad mask variant too: its root SRVs must not push a pipeline that fit past 64
        // dwords, and its stage cannot fall back to the lists (`larp-gpu`'s `host::bindings`).
        let (quad, handles) = lower::with_quad_mask(|| constants_cs(&body));
        assert!(quad.direct_constants.is_empty() && !quad.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
    }

    /// A constant view read at an offset the code computes, read as a buffer too, or in a
    /// table the code also reads at a place it computes stays in the lists.
    #[test]
    fn a_constant_view_read_otherwise_stays_in_the_lists() {
        let load = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET);
        // At s0, a root constant.
        let computed = [&load[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 0, 0), &[vop1(0x001, 0, sgpr(17))]].concat();
        // At 16, and as a buffer (`buffer_load_dword v0, off, s[12:15], 0`).
        let as_buffer = [&load[..], &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET), &mubuf(0x0C, 0, 0, 12, false, 0)].concat();
        // At 16, beside a descriptor of the table at s7 = s0 << 5 (`s_lshl_b32 s7, s0, 5`).
        let picked = [
            &load[..],
            &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET),
            &[0x8000_0000 | 0x1E << 23 | 7 << 16 | 133 << 8],
            &smem(S_LOAD_DWORDX4, 20, 4, 0, 7),
            &smem(S_BUFFER_LOAD_DWORD, 24, 20, 0, NO_SOFFSET),
            &[vop1(0x001, 0, sgpr(24))],
        ]
        .concat();
        for (what, body) in [("computed", computed), ("as a buffer", as_buffer), ("picked", picked)] {
            let (shader, handles) = constants_cs(&body);
            assert!(shader.direct_constants.is_empty(), "{what}: {:?}", shader.direct_constants);
            assert!(!shader.root_srvs.iter().any(|&s| super::super::is_direct_constant_slot(s)), "{what}");
            assert!(handles >= 2, "{what}: the view's heap handle too");
        }
    }

    /// A view read through a root SRV of its own that the code reads otherwise too (here as a
    /// buffer, which [`lower`]'s own search would not have taken) is read through the lists at
    /// the attempt after: the translation stands, with no root SRV of its own.
    #[test]
    fn a_root_srv_view_found_read_otherwise_goes_back_to_the_lists() {
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.extend(mubuf(0x0C, 0, 0, 12, false, 0));
        lower::FORCED_DIRECT.set(Some(((1, 1), 32, 1)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(lower::FORCED_DIRECT.take(), None, "taken");
        assert!(shader.direct_constants.is_empty(), "{:?}", shader.direct_constants);
        assert!(!shader.root_srvs.iter().any(|&s| super::super::is_direct_constant_slot(s)));
        assert!(handles >= 2);
    }

    /// Sixteen constant views, entry 16 read three times and entry 15 twice: a mesh program
    /// reads as many through root SRVs of their own as keep its bindings within 30 dwords,
    /// most read first, then by place; a compute program all sixteen, within 56.
    #[test]
    fn root_srvs_of_constant_views_keep_within_the_stages_budget() {
        let views = |table: u8| {
            let mut body = Vec::new();
            for entry in 1..=16u32 {
                body.extend(smem(S_LOAD_DWORDX4, 16, table, 32 * entry, NO_SOFFSET));
                for k in 0..entry.saturating_sub(13).max(1) {
                    body.extend(smem(S_BUFFER_LOAD_DWORD, 20 + k as u8, 16, 4 * k, NO_SOFFSET));
                }
            }
            body
        };
        let order = |s: &HostShader| s.direct_constants.iter().map(|d| (d.root_slot, d.entry)).collect::<Vec<_>>();
        let (mesh, _) = mesh_translated(&views(8));
        let kept = mesh.direct_constants.len();
        assert!((3..16).contains(&kept), "{:?}", order(&mesh));
        assert!(root_dwords(&mesh) <= 30, "{} dwords: {:?}", root_dwords(&mesh), order(&mesh));
        let want: Vec<(u8, u32)> =
            [16, 15].into_iter().chain(1..).take(kept).enumerate().map(|(k, e)| (128 + k as u8, e)).collect();
        assert_eq!(order(&mesh), want);
        let compute = build_cs_full(&views(4), false, [1, 1, 1], false, true, None, 0, |_| {});
        assert_eq!(compute.direct_constants.len(), 16, "{:?}", order(&compute));
        assert!(root_dwords(&compute) <= 56, "{} dwords", root_dwords(&compute));
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set: then an error if either cannot be turned on or the device has no
    /// info queue (no debug layer on it), rather than a device without them.
    fn checked_device(warp: bool) -> Result<Host, String> {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        if gbv {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                D3D12GetDebugInterface(&mut debug)
                    .map_err(|e| format!("LARP_TEST_GBV: no debug interface: {}", e.message()))?;
                let d = debug.ok_or("LARP_TEST_GBV: no ID3D12Debug1 for GPU-based validation")?;
                d.EnableDebugLayer();
                d.SetEnableGPUBasedValidation(true);
            }
        }
        let host = device(warp)?;
        if gbv {
            host.device
                .cast::<ID3D12InfoQueue>()
                .map_err(|e| format!("LARP_TEST_GBV: the device has no info queue: {}", e.message()))?;
        }
        Ok(host)
    }

    /// Forgets the debug layer's stored messages on `host`'s device.
    fn clear_debug_messages(host: &Host) {
        if let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: a plain call on a live info queue.
            unsafe { queue.ClearStoredMessages() };
        }
    }

    /// The debug layer's stored messages on `host`'s device (none without it), each with its
    /// severity (`D3D12_MESSAGE_SEVERITY`: 0 corruption, 1 error, 2 warning, 3 info, 4 message).
    /// An error if the device has no info queue (no debug layer).
    fn debug_messages(host: &Host) -> Result<Vec<(i32, String)>, String> {
        let queue = host.device.cast::<ID3D12InfoQueue>().map_err(|e| format!("no info queue: {}", e.message()))?;
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push((m.Severity.0, String::from_utf8_lossy(b).into_owned()));
                }
            }
        }
        Ok(out)
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            // (the root signature indexes the sampler heap too: one must be bound)
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through. With
    /// `LARP_TEST_GBV` (the debug layer and GPU-based validation) the hardware backend must run
    /// and the debug layer must report no corruption, error or warning; WARP may refuse the
    /// console's wave size.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        let gbv = std::env::var_os("LARP_TEST_GBV").is_some();
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        let mut ran = Vec::new();
        let mut skipped = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let host = match checked_device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    skipped.push(format!("{backend}: no device: {e}"));
                    continue;
                }
            };
            // (what the debug layer said of making the device, such as CheckFeatureSupport being
            // superseded under the Agility SDK, is not this program's)
            clear_debug_messages(&host);
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                skipped.push(format!("{backend}: no pipeline: {e}"));
                continue;
            }
            let got = run_two_views(&host, &shader);
            let messages = match debug_messages(&host) {
                Ok(messages) => messages,
                Err(e) if gbv => panic!("{backend}: LARP_TEST_GBV: {e}"),
                Err(_) => Vec::new(),
            };
            for (severity, m) in messages {
                eprintln!("{backend} debug layer ({severity}): {m}");
                if gbv && severity <= 2 {
                    wrong.push(format!("{backend}: debug layer message of severity {severity}: {m}"));
                }
            }
            ran.push(backend);
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        if gbv {
            assert!(ran.contains(&"hardware"), "LARP_TEST_GBV: the hardware backend did not run ({})", skipped.join("; "));
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    #[test]
    fn scoped_reachability_witness() {
        let plain: Vec<u32> = Vec::new();
        let skip32 = per_lane_skip();
        let skip64 = per_lane_skip64();
        // `v_mbcnt_lo_u32_b32 v1, -1, 0`: crosses 32-lane halves so wave64>32 on a
        // wave32 host enters split-wave lowering and calls `own_bits::find`.
        let cross_half = [0xD765_0001u32, 193 | (128 << 9)];
        let mut saw_own_positive = false;
        for wave64 in [false, true] {
            let skip = if wave64 { &skip64 } else { &skip32 };
            let bodies: [(&str, &[u32]); 3] = [
                ("plain", &plain),
                ("per_lane_skip", skip),
                ("cross_half", &cross_half),
            ];
            for threads in [32u32, 64, 128] {
                for host_wave32 in [false, true] {
                    for (label, body) in bodies {
                        super::super::own_bits::FIND_HITS.set(0);
                        super::super::alike::FIND_HITS.set(0);
                        lower::rayquery::SYNTHETIC_HITS.set(0);
                        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
                        let _ = build_cs_with(body, false, [threads, 1, 1], wave64, true);
                        lower::TEST_HOST_WAVE32.set(was);

                        let program = NativeProgram {
                            stage: HwStage::Cs,
                            wave64,
                            vgprs: 8,
                            layout: Vec::new(),
                            used: Vec::new(),
                            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [threads, 1, 1] }),
                            code: Vec::new(),
                        };
                        let gate13 = super::super::by_hash::tag13_gate(&program, host_wave32);
                        let own_hits = super::super::own_bits::FIND_HITS.get();
                        let alike_hits = super::super::alike::FIND_HITS.get();
                        let syn_hits = lower::rayquery::SYNTHETIC_HITS.get();
                        assert!(
                            own_hits == 0 || gate13,
                            "own_bits ran without tag 13 gate ({label}, wave64={wave64}, threads={threads}, host32={host_wave32})"
                        );
                        if own_hits > 0 {
                            saw_own_positive = true;
                        }
                        assert_eq!(alike_hits, 0, "alike ran for unlisted shader");
                        assert_eq!(syn_hits, 0, "synthetic ran for unlisted shader");
                    }
                }
            }
        }
        assert!(saw_own_positive, "expected at least one wave64>32 on wave32-host case to run own_bits::find");
    }

    fn build_native_fp16_cs(body: &[u32]) -> HostShader {
        let old = lower::TEST_NATIVE_FP16.replace(Some(true));
        let shader = build_valu_cs(body);
        lower::TEST_NATIVE_FP16.set(old);
        shader
    }

    #[test]
    fn native_fp16_keeps_f32_multiply_add_rounding() {
        // 1.5 x (1 + 2^-10) - 2^-24 lies below a half-precision midpoint.
        // Single rounding via `fused_half_sum` rounds it once to 0x3e01 under
        // both the widened path and the native FP16 opt-in (#4489 + #3600).
        let input = [[0x3e00_3e00, 0x3c01_3c01, 0x8001_8001, 0]];
        let programs: [(&[u32], u32); 3] = [
            // v_mov_b32 v0, v3; v_fmac_f16 v0, v1, v2
            (&[vop1(1, 0, vgpr(3)), vop2(0x36, 0, 2, vgpr(1))], 0x8001_3e01),
            // v_fma_f16 v0, v1, v2, v3
            (&[0xd74b_0000, 0x040e_0501], 0x0000_3e01),
            // v_pk_fma_f16 v0, v1, v2, v3 op_sel_hi:[1,1,1]
            (&[0xcc0e_4000, 0x1c0e_0501], 0x3e01_3e01),
        ];
        for (body, expected) in programs {
            let shader = build_native_fp16_cs(body);
            run_cases(&shader, &input, |backend, _, result| {
                assert_eq!(result, expected, "{backend}, {body:08x?}");
            });
        }
    }

    #[test]
    fn native_fp16_keeps_conversion_rounding_and_nan_bits() {
        let nearest = build_native_fp16_cs(&[vop1(0x00a, 0, vgpr(1))]);
        let toward_zero = build_native_fp16_cs(&[vop2(0x2f, 0, 2, vgpr(1))]);
        // The shaders read the first two words. The last two carry the expected
        // nearest-even result and the expected packed toward-zero result.
        let cases = [
            [0x3f80_1800, 0xbf80_1800, 0x3c01, 0xbc00_3c00],
            [0x3300_d959, 0xb300_d959, 0x0001, 0x8000_0000],
            [0x477f_f000, 0xc77f_f000, 0x7c00, 0xfbff_7bff],
            [0x7f80_0001, 0xffc0_1234, 0x7e00, 0xfe00_7e00],
        ];
        for (shader, expected) in [(&nearest, 2), (&toward_zero, 3)] {
            run_cases(shader, &cases, |backend, case, result| {
                assert_eq!(result, case[expected], "{backend}, {case:08x?}");
            });
        }
    }

    #[test]
    fn native_fp16_arithmetic_matches_widened_edge_cases() {
        fn build(body: &[u32], native: bool) -> HostShader {
            let old = lower::TEST_NATIVE_FP16.replace(Some(native));
            let shader = build_valu_cs(body);
            lower::TEST_NATIVE_FP16.set(old);
            shader
        }

        // Edge-case pairs covering smallest subnormal (0x0001), normal/subnormal
        // boundary (0x03ff / 0x0400), signed zeros (+/-0), and halfway ties (RNE)
        // in both normal and subnormal ranges.
        let scalar_pairs: [(u16, u16); 16] = [
            (0x0001, 0x0001), // min subnormal + / - / * min subnormal
            (0x0001, 0x8001), // min subnormal cancellation & sign
            (0x0001, 0x3c00), // min subnormal with 1.0
            (0x0001, 0x4000), // min subnormal with 2.0
            (0x03ff, 0x0001), // max subnormal + min subnormal -> min normal
            (0x0400, 0x0001), // min normal - min subnormal -> max subnormal
            (0x0400, 0x3800), // min normal * 0.5 -> subnormal
            (0x03ff, 0x4000), // max subnormal * 2.0 -> normal
            (0x0000, 0x0000), // +0 and +0
            (0x8000, 0x8000), // -0 and -0
            (0x0000, 0x8000), // +0 and -0
            (0x8000, 0x3c00), // -0 with 1.0
            (0x3c00, 0xbc00), // 1.0 + (-1.0) -> +0
            (0x3c00, 0x1000), // 1.0 + 2^-11 (halfway tie to even -> 0x3c00)
            (0x3c01, 0x1000), // (1 + ulp) + 2^-11 (halfway tie to even -> 0x3c02)
            (0x0003, 0x3800), // 3*min_sub * 0.5 (subnormal halfway tie -> 0x0002)
        ];
        let scalar_cases: Vec<[u32; 4]> = scalar_pairs
            .iter()
            .map(|&(a, b)| [u32::from(a), u32::from(b), 0, 0])
            .collect();
        let packed_cases: Vec<[u32; 4]> = scalar_pairs
            .chunks_exact(2)
            .map(|chunk| {
                let a = u32::from(chunk[0].0) | (u32::from(chunk[1].0) << 16);
                let b = u32::from(chunk[0].1) | (u32::from(chunk[1].1) << 16);
                [a, b, 0, 0]
            })
            .collect();

        // Scalar ops: v_add_f16, v_sub_f16, v_subrev_f16, v_mul_f16
        let scalar_ops: [(&str, [u32; 1]); 4] = [
            ("v_add_f16", [vop2(0x32, 0, 2, vgpr(1))]),
            ("v_sub_f16", [vop2(0x33, 0, 2, vgpr(1))]),
            ("v_subrev_f16", [vop2(0x34, 0, 2, vgpr(1))]),
            ("v_mul_f16", [vop2(0x35, 0, 2, vgpr(1))]),
        ];
        // Packed ops: v_pk_add_f16, v_pk_mul_f16 (op_sel_hi:[1,1])
        let packed_ops: [(&str, [u32; 2]); 2] = [
            ("v_pk_add_f16", [0xcc0f_0000, 0x1802_0501]),
            ("v_pk_mul_f16", [0xcc10_0000, 0x1802_0501]),
        ];

        let programs: Vec<(&str, &[u32], &[[u32; 4]])> = scalar_ops
            .iter()
            .map(|(n, b)| (*n, b.as_slice(), scalar_cases.as_slice()))
            .chain(packed_ops.iter().map(|(n, b)| (*n, b.as_slice(), packed_cases.as_slice())))
            .collect();

        for (name, body, cases) in programs {
            let widened = build(body, false);
            let native = build(body, true);
            let sfi0 = |dxil: &[u8]| {
                let c = crate::dxbc::Container::parse(dxil).unwrap();
                let f = c.part(crate::dxbc::FourCC(*b"SFI0")).unwrap();
                u64::from_le_bytes(f.data.try_into().unwrap())
            };
            assert_eq!(sfi0(&widened.dxil) & 0x4_0000, 0, "{name}: widened must not require native fp16");
            assert_ne!(sfi0(&native.dxil) & 0x4_0000, 0, "{name}: native must require native fp16");

            let mut expected: Vec<(String, [u32; 4], u32)> = Vec::new();
            run_cases(&widened, cases, |backend, case, result| {
                expected.push((backend.to_string(), case, result));
            });
            let mut idx = 0usize;
            run_cases(&native, cases, |backend, case, result| {
                let (ref exp_backend, exp_case, exp_result) = expected[idx];
                idx += 1;
                assert_eq!(backend, exp_backend);
                assert_eq!(case, exp_case);
                assert_eq!(
                    result, exp_result,
                    "{name} on {backend} case={case:08x?}: native={result:#010x} != widened={exp_result:#010x}"
                );
            });
            assert_eq!(idx, expected.len());
        }
    }

    /// `v_cvt_f16_f32` (to nearest even) through the emitter, on the hardware adapter and
    /// WARP: the conversion-free lowering (`lower.rs` `f16_bits_rne`) gives the bits of its
    /// CPU model (which `rne_tests` holds to the bit path) for every f16 tie and its
    /// neighbours over a stride of halves, both signs, the denormal, overflow and FTZ
    /// edges, infinity and NaN payloads.
    #[test]
    fn f16_narrowing_to_nearest_even_matches_its_model_on_the_gpu() {
        let mut inputs = vec![
            0x0000_0000, 0x0000_0001, 0x007F_FFFF, 0x0080_0000, 0x3300_0000, 0x3300_0001,
            0x3380_0000, 0x387F_E000, 0x387F_F000, 0x3880_0000, 0x3F80_0000, 0x477F_E000,
            0x477F_EFFF, 0x477F_F000, 0x4780_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001,
            0x7FC0_0000, 0x7FBF_E000, 0x7FFF_FFFF, 0x7FA0_2000,
        ];
        for h in (0u32..0x7C00).step_by(37).chain([0x3FF, 0x400, 0x7BFF]) {
            // The f32 value of half h and the tie above it, with their f32 neighbours.
            let v = if h < 0x400 {
                (h as f32 * 2f32.powi(-24)).to_bits()
            } else {
                (h & 0x3FF | 0x400) << 13 & 0x7F_FFFF | ((h >> 10) + 112) << 23
            };
            let tie = ((f32::from_bits(v) as f64 + 2f64.powi(((h >> 10).max(1) as i32) - 25)) as f32).to_bits();
            for b in [v, tie] {
                inputs.extend([b.wrapping_sub(1), b, b + 1]);
            }
        }
        let inputs: Vec<u32> = inputs.iter().flat_map(|&x| [x, x | 0x8000_0000]).collect();
        let cases: Vec<[u32; 4]> = inputs.iter().map(|&x| [x, 0, 0, 0]).collect();
        let shader = build_valu_cs(&[vop1(0x0A, 0, vgpr(1))]);
        let mut wrong = Vec::new();
        run_cases(&shader, &cases, |label, [x, ..], got| {
            let want = crate::emit::lower::f16_bits_rne_model(x, false);
            if got & 0xFFFF != want && wrong.len() < 20 {
                wrong.push(format!("{label}: {x:#010x} -> {:#06x}, want {want:#06x}", got & 0xFFFF));
            }
        });
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    mod div_chain_tests {
        use super::*;
        use crate::emit::{HostShader, host};

        const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
            ((op & 0x3F) << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32 & 0x1FF)
        }
        const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18) | ((src1 as u32 & 0x1FF) << 9) | (src0 as u32 & 0x1FF),
            ]
        }
        const fn vop3_neg(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, neg: u8) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((neg as u32 & 7) << 29)
                    | ((src2 as u32 & 0x1FF) << 18)
                    | ((src1 as u32 & 0x1FF) << 9)
                    | (src0 as u32 & 0x1FF),
            ]
        }
        const fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | ((sdst as u32 & 0x7F) << 8) | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18) | ((src1 as u32 & 0x1FF) << 9) | (src0 as u32 & 0x1FF),
            ]
        }

        fn run_both_backends(sh: &HostShader, cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let _one = host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (warp, label) in [(false, "hardware"), (true, "warp")] {
                if let Ok(host) = device(warp) {
                    let res = run(&host, sh, cases, None)
                        .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
                    out.push((label, res));
                }
            }
            assert!(!out.is_empty(), "neither hardware nor WARP D3D12 device available");
            out
        }

        #[test]
        fn div_chain_fold_matches_ieee_on_gpu() {
            // Full console RDNA 2 IEEE fdiv sequence: num = v1, den = v2 -> v0 = v1 / v2.
            // v5 = v_div_scale_f32(num, den, num) -> s12
            // v6 = v_div_scale_f32(den, den, num) -> vcc (106)
            // v7 = v_rcp_f32(v6)
            // v8 = v_fma_f32(-v6, v7, 1.0)
            // v7 = v_fma_f32(v8, v7, v7)
            // v8 = v_mul_f32(v5, v7)
            // v9 = v_fma_f32(-v6, v8, v5)
            // v8 = v_div_fmas_f32(v9, v7, v8) [reads vcc]
            // v0 = v_div_fixup_f32(v8, v2, v1)
            let mut body = Vec::new();
            body.extend_from_slice(&vop3b(0x16d, 5, 12, vgpr(1), vgpr(2), vgpr(1)));
            body.extend_from_slice(&vop3b(0x16d, 6, 106, vgpr(2), vgpr(2), vgpr(1)));
            body.push(vop1(0x02a, 7, vgpr(6)));
            body.extend_from_slice(&vop3_neg(0x14b, 8, vgpr(6), vgpr(7), 242, 1));
            body.extend_from_slice(&vop3(0x14b, 7, vgpr(8), vgpr(7), vgpr(7)));
            body.push(vop2(0x08, 8, vgpr(5), 7));
            body.extend_from_slice(&vop3_neg(0x14b, 9, vgpr(6), vgpr(8), vgpr(5), 1));
            body.extend_from_slice(&vop3(0x16f, 8, vgpr(9), vgpr(7), vgpr(8)));
            body.extend_from_slice(&vop3(0x15f, 0, vgpr(8), vgpr(2), vgpr(1)));

            // Unfolded control: breaks `v_div_scale` verification by feeding `v_div_fixup`
            // a perturbed `v_div_fmas` operand (extra `v_add_f32 v8, v8, 0.0` before fixup),
            // so it executes the exact software sequence without folding.
            let mut body_unfolded = body[..body.len() - 2].to_vec();
            body_unfolded.push(vop2(0x03, 8, 128, 8)); // v_add_f32 v8, 0.0, v8
            body_unfolded.extend_from_slice(&vop3(0x15f, 0, vgpr(8), vgpr(2), vgpr(1)));

            let sh_fold = build_valu_cs(&body);
            let sh_unfolded = build_valu_cs(&body_unfolded);
            assert!(
                sh_fold.dxil.len() + 400 < sh_unfolded.dxil.len(),
                "folded fdiv should shrink DXIL significantly: fold={} unfolded={}",
                sh_fold.dxil.len(),
                sh_unfolded.dxil.len()
            );

            let cases: Vec<[u32; 4]> = vec![
                [1.0f32.to_bits(), 3.0f32.to_bits(), 0, 0],
                [(-7.5f32).to_bits(), 2.25f32.to_bits(), 0, 0],
                [1e35f32.to_bits(), 1e-35f32.to_bits(), 0, 0],            // overflow -> +Inf
                [(-1e35f32).to_bits(), 1e-35f32.to_bits(), 0, 0],         // overflow -> -Inf
                [1e-35f32.to_bits(), 1e35f32.to_bits(), 0, 0],            // underflow -> +0
                [(-1e-35f32).to_bits(), 1e35f32.to_bits(), 0, 0],         // underflow -> -0
                [0x0040_0000, 2.0f32.to_bits(), 0, 0],                    // subnormal / 2.0
                [0x0080_0000, 4.0f32.to_bits(), 0, 0],                    // min normal -> subnormal
                [1.0f32.to_bits(), 0x0040_0000, 0, 0],                    // 1.0 / subnormal
                [0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0],               // 0 / 0 -> NaN
                [f32::INFINITY.to_bits(), f32::INFINITY.to_bits(), 0, 0], // Inf / Inf -> NaN
                [1.0f32.to_bits(), 0.0f32.to_bits(), 0, 0],               // +1 / +0 -> +Inf
                [(-1.0f32).to_bits(), 0.0f32.to_bits(), 0, 0],            // -1 / +0 -> -Inf
                [1.0f32.to_bits(), (-0.0f32).to_bits(), 0, 0],            // +1 / -0 -> -Inf
                [0.0f32.to_bits(), (-2.0f32).to_bits(), 0, 0],            // +0 / -2 -> -0
                [(-0.0f32).to_bits(), (-2.0f32).to_bits(), 0, 0],         // -0 / -2 -> +0
                [1.0f32.to_bits(), f32::INFINITY.to_bits(), 0, 0],        // 1 / Inf -> +0
                [f32::INFINITY.to_bits(), (-2.0f32).to_bits(), 0, 0],     // Inf / -2 -> -Inf
                [0x7FC0_0000, 1.0f32.to_bits(), 0, 0],                    // NaN / 1 -> NaN
                [1.0f32.to_bits(), 0x7FC0_0000, 0, 0],                    // 1 / NaN -> NaN
            ];
            let base = run_both_backends(&sh_unfolded, &cases);
            let fold = run_both_backends(&sh_fold, &cases);
            for ((label, rb), (_, rf)) in base.iter().zip(fold.iter()) {
                for (&[n, d, ..], (&gb, &gf)) in cases.iter().zip(rb.iter().zip(rf.iter())) {
                    let fb = f32::from_bits(gb);
                    let ff = f32::from_bits(gf);
                    if fb.is_nan() {
                        assert!(ff.is_nan(), "{label} {n:#x}/{d:#x}: expected NaN, got {gf:#x}");
                    } else if fb.is_infinite() || gb == 0 || gb == 0x8000_0000 {
                        assert_eq!(gf, gb, "{label} {n:#x}/{d:#x}: got {gf:#x}, want {gb:#x}");
                    } else {
                        let ulp = gb.abs_diff(gf);
                        assert!(ulp <= 2, "{label} {n:#x}/{d:#x}: ulp={ulp} got {gf:#x} want {gb:#x}");
                    }
                }
            }
        }
    }

    mod bfe_tests {
        use super::*;
        use crate::emit::{HostShader, host};

        const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18) | ((src1 as u32 & 0x1FF) << 9) | (src0 as u32 & 0x1FF),
            ]
        }
        const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
            (0x2 << 30)
                | ((op as u32 & 0x7F) << 23)
                | ((sdst as u32 & 0x7F) << 16)
                | ((src1 as u32) << 8)
                | src0 as u32
        }

        fn run_both_backends(sh: &HostShader, cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let _one = host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (warp, label) in [(false, "hardware"), (true, "warp")] {
                if let Ok(host) = device(warp) {
                    let res = run(&host, sh, cases, None)
                        .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
                    out.push((label, res));
                }
            }
            assert!(!out.is_empty(), "neither hardware nor WARP D3D12 device available");
            out
        }

        #[test]
        fn bfe_ubfe_ibfe_and_sbfe_match_rdna2_on_gpu() {
            // Test v_bfe_u32 (0x148), v_bfe_i32 (0x149), s_bfe_u32 (0x27), s_bfe_i32 (0x28),
            // including dynamic and literal src1 forms for s_bfe.
            let ref_bfe = |a: u32, off: u32, w: u32, signed: bool| -> u32 {
                let off = off & 31;
                if w >= 32 {
                    if signed { ((a as i32) >> off) as u32 } else { a >> off }
                } else if w == 0 {
                    0
                } else if w + off < 32 {
                    if signed {
                        (((a << (32 - w - off)) as i32) >> (32 - w)) as u32
                    } else {
                        (a << (32 - w - off)) >> (32 - w)
                    }
                } else if signed {
                    ((a as i32) >> off) as u32
                } else {
                    a >> off
                }
            };

            let cases: Vec<[u32; 4]> = vec![
                [0xDEAD_BEEF, 0, 8, 0],
                [0xDEAD_BEEF, 4, 12, 0],
                [0xDEAD_BEEF, 24, 10, 0], // w + off >= 32, bit31=1
                [0x7EAD_BEEF, 24, 10, 0], // w + off >= 32, bit31=0
                [0x8000_0001, 0, 1, 0],
                [0x8000_0001, 31, 1, 0],
                [0xABCD_1234, 5, 0, 0],  // w == 0
                [0xABCD_1234, 3, 31, 0],
                [0xABCD_1234, 5, 32, 0], // v_bfe wraps 32 -> 0; s_bfe keeps all bits
                [0xF000_0000, 4, 48, 0], // v_bfe wraps 48 -> 16; s_bfe keeps all bits
            ];

            // 1. v_bfe_u32 & v_bfe_i32
            for (op, signed, label) in [(0x148u16, false, "v_bfe_u32"), (0x149u16, true, "v_bfe_i32")] {
                let body = vop3(op, 0, vgpr(1), vgpr(2), vgpr(3));
                let sh = build_valu_cs(&body);
                for (backend, res) in run_both_backends(&sh, &cases) {
                    for (&[a, off, w, _], &got) in cases.iter().zip(res.iter()) {
                        let want = ref_bfe(a, off, w & 31, signed);
                        assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                    }
                }
            }

            // 2. Dynamic s_bfe_u32 & s_bfe_i32 (src1 = (w << 16) | off passed in s1)
            let s_cases: Vec<[u32; 4]> = cases
                .iter()
                .map(|&[a, off, w, _]| [a, (w << 16) | (off & 31), 0, 0])
                .collect();
            for (op, signed, label) in [(0x27u8, false, "s_bfe_u32"), (0x28u8, true, "s_bfe_i32")] {
                let body = [sop2(op, 12, 0, 1), vop1(0x001, 0, sgpr(12))];
                let sh = build_valu_cs(&body);
                for (backend, res) in run_both_backends(&sh, &s_cases) {
                    for (&[a, off, w, _], &got) in cases.iter().zip(res.iter()) {
                        let want = ref_bfe(a, off, w & 0x7F, signed);
                        assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                    }
                }
            }

            // 3. Literal-operand s_bfe_u32 & s_bfe_i32 (tests both w < 32 and w >= 32 constant paths)
            let inputs: Vec<[u32; 4]> = vec![
                [0xDEAD_BEEF, 0, 0, 0],
                [0x7EAD_BEEF, 0, 0, 0],
                [0x8000_0001, 0, 0, 0],
                [0x0000_0000, 0, 0, 0],
            ];
            for (off, w) in [(5u32, 0u32), (24, 10), (5, 32), (4, 48)] {
                let lit = (w << 16) | (off & 31);
                for (op, signed, label) in [(0x27u8, false, "s_bfe_u32_lit"), (0x28u8, true, "s_bfe_i32_lit")] {
                    let body = [sop2(op, 12, 0, 0xFF), lit, vop1(0x001, 0, sgpr(12))];
                    let sh = build_valu_cs(&body);
                    for (backend, res) in run_both_backends(&sh, &inputs) {
                        for (&[a, ..], &got) in inputs.iter().zip(res.iter()) {
                            let want = ref_bfe(a, off, w, signed);
                            assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                        }
                    }
                }
            }
        }
    }
}
