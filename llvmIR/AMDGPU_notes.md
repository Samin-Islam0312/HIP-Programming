# AMDGPU Backend Notes for PaFEx — IR-level FP-exception instrumentation

Source: LLVM "User Guide for AMDGPU Backend" (llvm.org/docs/AMDGPUUsage.html).
Scoped to what a bit-pattern FP-exception pass actually touches: target IDs,
address spaces, FP mode/rounding, the math-library/intrinsic surface, and the
cross-architecture story. ELF/DWARF/calling-convention/PAL sections are
deliberately omitted as out of scope.

---

## 1. The MI100/200/300 question, answered

**There is no per-chip LLVM IR specification.** All AMD compute GPUs share one
target triple architecture — `amdgcn` — and the IR your pass operates on
(`fmul double`, `bitcast`, `icmp`, `atomicrmw` on `addrspace(1)`) means the
same thing on every one of them. What changes between chips is the *processor
target ID* you compile for (`--offload-arch=`) and the backend lowering below
the IR, not the IR your pass reads or writes.

From the processor table (the "GCN GFX9 (Vega)" / CDNA block), the AMD Instinct
data-center parts:

| Card                    | Target ID (`--offload-arch`) | Family | Notes |
|-------------------------|------------------------------|--------|-------|
| Instinct MI100          | `gfx908`                     | CDNA1  | sramecc, xnack |
| Instinct MI210/250/250X | `gfx90a`                     | CDNA2  | **your MI200 target**; sramecc, tgsplit, xnack |
| Instinct MI300X/MI300A  | `gfx942`                     | CDNA3  | sramecc, tgsplit, xnack, kernarg preload |
| Instinct MI350-class    | `gfx950`                     | CDNA(next) | listed, TBA products |

So the only thing that changes across MI100→200→300 in *your* codebase is the
arch string passed at compile time. The pass `.cpp` is identical. This is the
concrete evidence for the "bit-level checks are architecture-agnostic" claim
the project rests on — it's not just a hope, it's how the backend is structured:
one `amdgcn` target, per-processor IDs underneath.

What *does* differ per chip, and is worth a sentence in the paper's portability
section:
- Available `llvm.amdgcn.*` intrinsics grow with newer families (more matrix/
  dot-product ops on CDNA3 vs CDNA1). None of these are FP scalar ops your
  detectors care about, so collection is unaffected.
- Default FP/denormal mode can differ (see §3).
- Target *features* differ (sramecc, tgsplit, xnack, kernarg preload) — these
  affect codegen/loading, not FP semantics.

### Target ID feature suffixes
`--offload-arch` can carry features: `gfx90a:sramecc+:xnack-`. For
reproducibility in the paper, record the *canonical* target ID actually used
(features in alphabetical order). `rocminfo` reports the device's real
feature state; a mismatch between compiled features and device features "may
result in incorrect execution or a reduction in performance" per the docs.

---

## 2. Address spaces — confirms the counter-array design

From the AMDGPU Address Spaces table:

| Space          | LLVM AS # | Hardware |
|----------------|-----------|----------|
| Generic (flat) | 0         | flat     |
| **Global**     | **1**     | global   |
| Region (GDS)   | 2         | GDS      |
| **Local (LDS)**| **3**     | LDS (shared) |
| Constant       | 4         | (same as global) |
| Private        | 5         | scratch  |

This is the authority for why the counter arrays needed no change in the port:
**addrspace(1) is global on both NVPTX and AMDGCN.** The `fp_counters`,
`fp_site_counters`, and `fp_result_counters` global arrays, and the
`atomicrmw` increments against them, are correct as-is on `amdgcn`.

Two consequences for the pass:
- The removed CTA-staging path would have used **addrspace(3) = LDS** on AMD
  (it was NVPTX shared, addrspace(3) there too — numerically coincident but
  semantically the LDS/group space here). Having deleted staging, there is no
  addrspace(3) code to port. Clean.
- AMDGPU `private` is **addrspace(5)**, not 0. This matters only if the pass
  ever `alloca`s (it doesn't on the device side) — `alloca` must use the
  alloca/private address space on AMDGPU. Our device instrumentation adds only
  global atomics, so this never bites. (The host pass's `alloca` in the readback
  accessors is host code, unaffected.)

---

## 3. FP mode, rounding, denormals — the task-3/task-4 axis on AMD

This is where AMD genuinely diverges from NVIDIA, and the docs make the
mechanism explicit.

### Rounding is a MODE REGISTER, not per-instruction
`llvm.get.rounding` / `llvm.set.rounding`: "AMDGPU supports two separately
controllable rounding modes depending on the floating-point type. One controls
float, and the other controls both double and half." Rounding lives in the
MODE register, set wave-uniformly — there is **no per-op rounding intrinsic**
like NVPTX's `llvm.nvvm.add.rz/.rm/.rp`.

Direct consequences for the pass:
- The `getRoundingMode()` logic that sniffs `.rz/.rm/.rp` suffixes on NVVM
  intrinsic *names* will simply never fire on AMD (those names don't exist
  there) and fall through to `RM_DEFAULT`. That's correct behavior, not a bug:
  AMD overflow detection runs the round-to-nearest (`RM_DEFAULT` → result is
  inf) path.
- This is exactly why the four CUDA `round_*` overflow tests collapse to one
  default-rounding test on AMD. Documented as a real target difference.
- "To nearest, ties away from zero is not a supported mode" on AMDGPU — another
  small portability footnote.

### FP environment and exceptions exist in hardware
`llvm.get.fpenv`/`set.fpenv`: the AMDGPU FP environment is "a 64-bit
concatenation of the MODE and TRAPSTS registers," storing "rounding mode,
denormalization mode, enabled traps, and floating point exceptions."
`llvm.get.fpmode.i32` notes "Bits 12:18 are the exception mask."

This is interesting context but NOT a shortcut for the tool: those registers
are hardware sticky/trap state, not per-site origination counts. PaFEx's whole
thesis is per-operation, per-source-line origination-vs-propagation detection,
which the MODE/TRAPSTS bits cannot give you (they're global sticky flags). So we
keep the bit-pattern approach; the hardware FP env is at most a coarse
cross-check.

### Denormal flushing — the IEEE-vs-Fast analogue, but DIFFERENT from NVIDIA
The denormal mode is part of the MODE register and is controlled at compile
time (clang `-fgpu-flush-denormals-to-zero` / the underlying
`-fdenormal-fp-math` attributes), and the **default differs by GPU family**.
The `llvm.log2`/`llvm.exp2` entries even note "Float instruction does not
natively support denormal inputs" — i.e. some hardware FP32 paths flush by
construction.

For the study this means the AMD "fast/FTZ" axis is a *different flag with a
different default* than NVIDIA's `-ftz`. The asymmetry is itself a result:
- NVIDIA axis: `-ffast-math -fdenormal-fp-math-f32=preserve-sign` toggles FTZ.
- AMD axis: `-fgpu-flush-denormals-to-zero` (+ per-precision
  `-fdenormal-fp-math`), with FP64 generally preserving denormals and FP32
  default varying by arch.
- The `amdgpu.ignore.denormal.mode` module-flag/metadata exists to let the
  frontend relax denormal handling — worth grepping for in generated IR when
  documenting what mode a given build actually used.

**Document per build:** ROCm version, canonical target ID, `-O` level, the
denormal flag and whether explicit or default, FMA contraction setting. Do not
trust defaults to be stable across ROCm releases.

---

## 4. Math library & intrinsic surface — what `collectInstructions` must match

The page's intrinsic table lists the native AMDGPU FP intrinsics. The ones in
scope for FP-exception collection:

- `llvm.amdgcn.sqrt` — "direct access to v_sqrt_f64, v_sqrt_f32, v_sqrt_f16."
  Already in the collector (alongside `llvm.sqrt` and `__ocml_sqrt_`).
- `llvm.sqrt` (generic) — "Implemented for double, float and half." Covered.
- `llvm.fma`/`llvm.fmuladd` — generic, lowered by the backend. Covered.
- `llvm.amdgcn.rcp` — reciprocal; appears under fast-math. This is why the pass
  has a dedicated `OP_RCP` (single-operand; routing it through the two-operand
  div detectors would read past its arg list). rcp(±0)→±inf = divideByZero.
- `llvm.amdgcn.log`/`llvm.amdgcn.exp2` — log2/exp2 hardware ops. Not currently
  collected; only relevant if you extend coverage to transcendental exception
  behavior. Note the 1ULP accuracy and no-denormal caveat if you do.

Device math library (ROCm equivalent of CUDA libdevice):
- **OCML** (`__ocml_*`) — the math library; `__ocml_sqrt_f32`, `__ocml_logb_f64`,
  etc. The collector matches `__ocml_sqrt_` and `logb`-containing names.
- **OCKL** (`__ockl_*`) — kernel library (workitem/atomics helpers).
- **OCLC** (`__oclc_*`) — control constants (isa version, FTZ-on flags, etc.).

The library filter (`isLibraryInternal`) skips `__ocml_/__ockl_/__oclc_/__hip_`
bodies, plus rocprim/hipcub. Once these are inlined into user kernels, the
inlined FP ops ARE instrumented as part of the user function — the desired
origination-level coverage. This mirrors the libdevice handling on the CUDA
side.

`llvm.amdgcn.readfirstlane`/`readlane`/`writelane` and the
`llvm.amdgcn.wave.reduce.*` family are wave-level ops; not FP-exception sites,
ignored. (Relevant only if warp/wave dedup is ever revisited — which it was
abandoned on the NVIDIA side.)

---

## 5. Pass-readiness checklist (already handled vs. to-verify)

Already handled in the device pass:
- [x] `amdgcn` triple gating (classifyModule)
- [x] `CallingConv::AMDGPU_KERNEL` kernel detection
- [x] addrspace(1) counter arrays (correct on both targets)
- [x] ROCm library filter (`__ocml_/__ockl_/__oclc_/__hip_/rocprim/hipcub`)
- [x] `llvm.amdgcn.sqrt/fma/rcp` + `__ocml_*` collection
- [x] generic `llvm.fabs` accepted in decomposed-logb matcher
- [x] rounding-mode sniffing degrades to RM_DEFAULT on AMD (correct)

To verify empirically on real gfx90a hardware (cannot be checked statically):
- [ ] `__ocml_logb_f32(0)` actually returns -inf and the bit pattern triggers
      the divzero detector (OCML exception behavior not guaranteed bit-identical
      to libdevice)
- [ ] FP32 denormal default on gfx90a: does an underflow test yield a subnormal
      or a flushed zero? (Determines whether subnormal-site counts are nonzero
      by default.)
- [ ] Whether the HIP pipeline emits `__hip_register_globals` in host IR (the
      HostPass keys on this name)
- [ ] `-fgpu-rdc` vs non-rdc: which mode the HIP device-bitcode flow naturally
      produces, and whether the pass sees a merged module or per-TU modules

---

## 6. One-paragraph version for the paper

"Although NVIDIA and AMD GPUs differ in ISA, calling convention, and math-
library implementation, both are represented in LLVM through a single
target-independent IR layer: NVIDIA via the `nvptx64` target and AMD via the
single `amdgcn` target, under which individual processors (MI100=`gfx908`,
MI200=`gfx90a`, MI300=`gfx942`) are selected only at code-generation time.
Because PaFEx's exception checks operate on the IEEE 754 binary encodings via
bitcast/integer-compare sequences — `fmul`, `bitcast`, `icmp`, and
`atomicrmw` on the global address space (LLVM addrspace 1 on both targets) —
the instrumentation logic is identical across vendors and across AMD GPU
generations. Target-specific handling is confined to module gating, kernel-
calling-convention detection, math-library symbol filtering (`__nv_*` libdevice
vs `__ocml_*` OCML), and the recognition of vendor reciprocal/rounding
intrinsics. Notably, AMDGPU encodes rounding mode in a hardware mode register
rather than per-instruction, so NVIDIA's four rounding-mode overflow variants
reduce to a single default-rounding case on AMD; and the denormal-flush
default, which governs subnormal-origination counts, is itself architecture-
and compile-flag-dependent — a difference PaFEx is positioned to quantify."
