# Opex

[![Latest Release](https://img.shields.io/github/v/release/subbon/opex?label=latest%20release)](https://github.com/subbon/opex/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**Opex** is a performance-focused fork of [LarpCity (`larp`)](https://github.com/larpcity/larp) / [VIctory](https://github.com/Marvisak/VIctory), a compatibility layer that runs an Xbox Series title natively on Windows D3D12 from files the user supplies.

Opex focuses on **hardware-verified GPU, DXIL shader-compiler, ray-tracing, and CPU submission optimizations** for modern Windows D3D12 / NVIDIA RTX GPUs (SM 6.2–6.6, DXR 1.2), with every milestone validated by warm-cache A/B benchmarks and visual regression checks.

**This repository contains no game files, code, or assets.** You must supply your own legal files. This project is independent and is not affiliated with or endorsed by any title developer or publisher.

---

## Verified Hardware A/B Benchmarks

Measured on **Windows 11 x64 + NVIDIA RTX 4070 Ti SUPER 16 GB**, native `2560x1440 → 3840x2160` output, **DXR 1.2 ON**, **DLSS / Frame Generation OFF**, warm PSO cache, stationary scene window, `0 ERROR`, `0` PSO queue/drops:

| Version | Branch / Tag | Avg FPS | vs Stock | p50 | p95 | Key Additions |
|---|---|---:|---:|---:|---:|---|
| **Stock baseline** | `abba-b1` | 42.657 | — | 22.908 ms | 27.297 ms | Baseline reference |
| **[Opex v1.0](https://github.com/subbon/opex/releases/tag/opex-v1.0)** | `opex-v1.0` (`3b7f2ffb`) | **46.845** | **+9.8%** | 20.885 ms | 24.513 ms | Native SM 6.2 FP16 lowering (`LARP_FP16_FULL`, upstream [PR #3600](https://github.com/larpcity/larp/pull/3600)), CPU copy/draw fast-paths |
| **[Opex v2.2](https://github.com/subbon/opex/releases/tag/opex-v2.2)** | `opex-v2.2` (`9fcb6f70`) | **49.478** | **+16.0%** | 19.820 ms | 23.331 ms | Recording priorities, buffer-ahead, AVX2/movsq safecopy, SpanSet & descriptor reuse, CoW BLAS sharing, wave-batched mip barriers, `WaitOnAddress` fence wait, native f32→f16 narrow, in-place `clzero`/`monitorx` patching |
| **[Opex v2.3](https://github.com/subbon/opex/releases/tag/opex-v2.3)** | `opex-v2.3` (`51b84551`) | **50.75** (`18.51 ms` GPU) | **+19.0%** | 19.31 ms | 22.73 ms | 4-dword vector `rawBufferLoad` batching (`crates/larp-shader`) |
| **[Opex v2.4](https://github.com/subbon/opex/releases/tag/opex-v2.4)** | `opex` / `opex-v2.4` | **54.07–54.48** (`17.72 ms` GPU, **-4.2% GPU**, +7.0% `card` FPS) | **+26.8%** | 18.03–18.31 ms | 20.44–20.55 ms | Wave32 single-wave mesh shaders (`-8%` to `-32.5%` across all 6 mesh passes), `LARP_F16_RTZ_NATIVE`, CFG simplify, float phi retype, bit-exact `legacy_mul` fold, masked select elision (`LARP_SHADER_OPT=639` default, `HOIST`/`LICM` opt-in), Wave32 `keep_old` & `lds_batch`, division-free normalized loads (`norm_scales`), RayQuery `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` + vectorized `trace_shadow_rays`, **-40%** shader translate time |

---

## Repository Branches

| Branch | Purpose |
|---|---|
| **[`opex`](https://github.com/subbon/opex/tree/opex)** *(default)* | Latest hardware-verified stable Opex release (**v2.4**) |
| **[`feat/opex-v2`](https://github.com/subbon/opex/tree/feat/opex-v2)** | Active integration & testing branch (**v2.5**) |
| **[`pr/fp16-native-full`](https://github.com/subbon/opex/tree/pr/fp16-native-full)** | Clean upstream branch for [`larpcity/larp#3600`](https://github.com/larpcity/larp/pull/3600) |
| **[`main`](https://github.com/subbon/opex/tree/main)** | Clean upstream mirror |

---

## Key Runtime Switches

All standard `larp` environment variables and CLI commands remain supported (`docs/environment-variables.md`). Recommended switches for Opex v2.3 / v2.4 on NVIDIA RTX (SM 6.2+):

```powershell
# Shader compiler & native FP16 optimizations
$env:LARP_FP16_FULL       = '1'      # Native SM 6.2 FP16 lowering (upstream PR #3600)
$env:LARP_HOST_FLOAT      = '1'      # NVIDIA native FMax/FMin/med3/legacy_mul fast-paths
$env:LARP_SHADER_OPT      = '639'    # Default on v2.4 (127 | MASKED_SELECT; HOIST/LICM opt-in via 1023)
$env:LARP_F16_RTZ_NATIVE  = '1'      # v2.4: native hardware f32->f16 RTZ on NVIDIA

# CPU scheduling & recording
$env:LARP_RECORD_SIDE     = '1'
$env:LARP_RECORD_SIDE_PARTS = 'priority'
$env:LARP_BULK_CORES      = 'after_warm'
```

> **Note:** Changing shader-compiler flags (`LARP_FP16_FULL`, `LARP_SHADER_OPT`, `LARP_F16_RTZ_NATIVE`, etc.) produces new pipeline cache keys; allow a one-time warm-up pass when switching versions.

---

## Building from Source

Requirements: **Windows 10/11 x64**, **Rust (`stable`)**, **Visual Studio 2022 C++ Build Tools**, and **Windows 10/11 SDK** (including `dxc.exe` for `shaders/replace/`).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo test -p larp-shader --tests
cargo build --release -p larp
```

Outputs:
- `target\release\larp.exe`
- `target\shader-replace\*.dxil` (compiled automatically from `shaders\replace\*.hlsl`)

Copy `target\release\larp.exe` and `target\shader-replace\` into your existing `Larp\bin\` folder (alongside `D3D12\`, `dlss\`, and `fsr\`). On NVIDIA GPUs, make sure the driver shader heap is raised once from an Administrator PowerShell:

```powershell
.\bin\larp.exe nv-profile --mb 2048
```

For full setup, controls, troubleshooting, and crash-code documentation, see [`docs/`](docs/).

---

## Credits & License

Opex stands on the shoulders of the open-source community:
- **[LarpCity (`larp`)](https://github.com/larpcity/larp)** (`GPL-3.0-or-later`) and its contributors (including PR authors for `#1967`, `#3505`, `#3586`, `#3758`, `#3765`, `#3883`, `#4293`, `#4534`, `#4536`, `#4566`, `#4584`, `#5343`, `#5409`, `#5449`).
- **[VIctory](https://github.com/Marvisak/VIctory)** (`GPL-3.0-or-later`) and original CNF `larp` (`1c2a608`, `GPL-3.0-or-later`).
- **[`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd)** (`GPL-3.0-or-later`, division-free normalized load scales from `#833`).
- **[`RicerBoy/DropItLikeItsHot`](https://github.com/RicerBoy/DropItLikeItsHot)** and community performance forks (`GPL-3.0-or-later`).
- **[Darner](https://github.com/tyr0nsur/Darner)** (`GPL-3.0-or-later`) and **[XCL](https://github.com/ivall/xcl)** (`GPL-2.0-only`, behavioral reference).

Licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE).
