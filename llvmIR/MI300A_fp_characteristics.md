# FP-Operation Characteristics of AMD Instinct MI300A (gfx942)

Empirical characterization from running the PaFEx basic tests as PLAIN HIP
programs (no instrumentation) on OACISS `odyssey`, ROCm 7.2.4, AMD clang 22.0.0,
`--offload-arch=gfx942`, compiled at `-O0`.

Purpose: establish ground-truth FP behavior of MI300A BEFORE instrumenting, so
the instrumented PaFEx counts can be validated against known-correct behavior,
and so cross-vendor (NVIDIA A100 sm_80 vs AMD MI300A gfx942) differences are
documented.

These results are from self-checking test programs; "PASS" means the hardware
produced the IEEE-expected bit pattern.

---

## 1. Division by zero (IEEE 754 §7.3) — FULL AGREEMENT with NVIDIA

`divByZero` test: **9/9 PASS.**

| Operation        | Result | Sign | IEEE-correct? |
|------------------|--------|------|---------------|
| +5 / +0          | +Inf   | +    | yes |
| +5 / −0          | −Inf   | −    | yes |
| −5 / +0          | −Inf   | −    | yes |
| −5 / −0          | +Inf   | +    | yes |
| +1 / +0          | +Inf   | +    | yes |
| +1 / −0          | −Inf   | −    | yes |
| +0.0001 / +0     | +Inf   | +    | yes |
| −0.0001 / +0     | −Inf   | −    | yes |
| 0 / 0            | NaN    | n/a  | yes (invalid, not divzero) |

**Finding:** MI300A produces bit-exact IEEE division-by-zero results, including
correct sign via XOR of operand signs, and correctly distinguishes 0/0 (→ NaN,
invalid operation) from x/0 (→ ±Inf, divideByZero). Identical to NVIDIA. This is
expected: results are infinities/NaN, which are unaffected by denormal handling.
A clean cross-vendor agreement point ("negative control" direction).

---

## 2. Invalid operations (IEEE 754 §7.2) — FULL AGREEMENT

`invalid/sqrt` and related tests: PASS.
- `sqrt(negative)` → NaN (isNaN = YES). Correct.
- `sqrt(4)` → 2.0 (isNaN = NO). Correct (valid input not flagged).
- 0×∞, ∞−∞, 0/0 → NaN in the other invalid tests.

**Finding:** Invalid-operation → NaN behavior is IEEE-correct and matches
NVIDIA. Again expected: NaN is not subject to flushing.

---

## 3. Underflow / subnormals (IEEE 754 §7.5) — MOSTLY PRESERVED, library edge cases flush

This is the interesting axis (where vendors *can* differ). Two tests:

### `underflow/basic` — 8 different operations
| # | Operation              | Result        | Denormal? | Notes |
|---|------------------------|---------------|-----------|-------|
| 0 | FLT_MIN / 100          | 1.175e-40     | YES       | underflow, denormal preserved |
| 1 | FLT_MIN × 0.01         | 1.175e-40     | YES       | preserved |
| 2 | (FLT_MIN+ε) − FLT_MIN  | 1.175e-39     | YES       | preserved |
| 3 | denorm + denorm        | 2.351e-39     | YES       | preserved |
| 4 | sqrt(FLT_MIN)          | 1.084e-19     | NO        | **legitimately NOT underflow** — sqrt of a tiny number is ~1e-19, far from subnormal range. Correct behavior, not a flush. |
| 5 | exp(-100)              | 3.783e-44     | YES       | preserved (deep subnormal) |
| 6 | pow(0.1, 40)           | 1.000e-40     | YES       | preserved |
| 7 | log(1 + FLT_MIN)       | 0.000000e+00  | NO        | **FLUSHED to zero** — should be ~FLT_MIN (subnormal); came out 0 |

Summary line reads "6/8" but the correct interpretation is:
- 6 cases: genuine underflow, **denormal preserved** (not flushed).
- case 4 (sqrt): correctly NO underflow — the result isn't tiny. Not a flush.
- case 7 (log): the **only genuine flush** — a math-library (OCML) path.

### `underflow/gradual` — repeated halving from FLT_MIN
Steps 1–6 all produced real DENORMAL values (5.9e-39 → 1.1e-44) before reaching
zero at step 7. **Gradual underflow works**: the value walks down through the
subnormal range rather than abruptly flushing to zero.

### Does `-fno-gpu-flush-denormals-to-zero` change anything?
No — recompiling `underflow/basic` with that flag still gave 6/8. The case-7
flush is **not** a global compiler FTZ default that the flag toggles; it is
specific to the `log` (OCML library) computation path.

**Findings (underflow):**
- MI300A **preserves FP32 denormals** for basic arithmetic (div, mul, add, sub)
  and for gradual underflow. It is NOT a blanket flush-to-zero device by default.
- The only flush observed was inside an OCML math-library call (`log`), i.e. an
  implementation detail of that library function, not a property of the FP
  hardware or a global compile flag.
- This largely **agrees with NVIDIA** for basic arithmetic, which means
  subnormal-origination detection should behave similarly on both vendors for
  plain `fadd/fmul/fdiv` — a useful (if undramatic) cross-vendor result.

---

## 4. Rounding modes — ARCHITECTURAL DIVERGENCE from NVIDIA

The four CUDA rounding-mode tests (`round_zero`, `round_positive`,
`round_negative`, and `underflow/rounding`) **do not compile on AMD**:

```
error: use of undeclared identifier '__fdiv_rz'; did you mean '__fdiv_rn'?
error: use of undeclared identifier '__fmul_ru'; ...
error: use of undeclared identifier '__fadd_rd'; ...
```

**Finding:** NVIDIA exposes per-operation directed rounding via device
intrinsics (`__fadd_rz/_ru/_rd`, `__fmul_*`, `__fmaf_*`, `__fdiv_*`) that lower
to NVPTX `.rz/.ru/.rd` instruction suffixes. AMD GPUs expose **no** per-operation
rounding intrinsics — rounding is a wave-uniform hardware MODE-register state.
The HIP toolchain only recognizes the round-to-nearest form (`_rn`), AMD's
default. Confirmed directly by the compiler ("did you mean `__fdiv_rn`?").

Consequence: the four NVIDIA directed-rounding exception tests have no AMD
analogue and collapse to a single round-to-nearest case (`round_nearest`, which
DOES compile and run). These four are retained as NVIDIA-only coverage; see
`tests/amd/_nvidia_only_rounding/`.

This is the cleanest cross-vendor architectural difference found so far, and it
is corroborated by the LLVM AMDGPU backend docs (rounding via MODE register, no
per-op rounding intrinsics).

---

## 5. Test-suite portability summary (basic tests, CUDA → HIP via hipify)

| Class      | Tests | gfx942 status |
|------------|-------|---------------|
| divZero    | divByZero, logB_test, logB_verify | all compile & pass |
| invalid    | sqrt, div, fma_zero_inf, inf_sub, mul_zero_inf | all compile & pass |
| overflow   | round_nearest | compiles & passes |
| overflow   | round_zero, round_positive, round_negative | **NO AMD form** (directed rounding) |
| underflow  | basic, gradual, denormal, iterative | compile & run; denormals preserved |
| underflow  | rounding | **NO AMD form** (directed rounding) |

hipify converted all API calls cleanly (0 warnings on the portable tests); the
only non-portable constructs were the directed-rounding device intrinsics, which
hipify correctly flagged as "unsupported device function" rather than silently
mistranslating.

---

## 6. Implications for the PaFEx pass on gfx942

1. **divzero / invalid detectors**: expected to match NVIDIA exactly (infinity/
   NaN production is identical). High confidence these port without surprises.
2. **subnormal / underflow detectors**: MI300A preserves denormals, so
   subnormal-origination counts should be meaningful (nonzero) on gfx942 — the
   detector won't be silently zeroed by hardware FTZ. The underflow-vs-subnormal
   gap (the FTZ signature the pass measures) will be small for basic arithmetic
   on this hardware, unlike a flush-by-default device.
3. **rounding-mode-aware overflow**: the pass's `getRoundingMode()` returns
   RM_DEFAULT on AMD (no `.rz/.rm/.rp` intrinsic names exist to match), which is
   correct — there is no per-op rounding to detect.
4. **OCML library flushing**: the one flush seen (`log`) lives inside an OCML
   call; since the pass's `isLibraryInternal` filter skips OCML bodies, the pass
   attributes exceptions at the user-call origination level, not inside OCML —
   consistent with the design.

These are predictions from hand-characterization; they will be checked once the
instrumented pass runs on gfx942 (Activity 2, not yet started).

---

## Caveats on this characterization

- All at `-O0`. Higher `-O` may contract `mul+add` → `fma` (changing rounding and
  whether a subnormal appears) and vectorize; re-characterize per `-O` level for
  the optimization study.
- FP32 focus; FP64 denormal behavior on gfx942 should be checked separately
  (MI300A is a CDNA3 part with strong FP64, generally denormal-preserving).
- "Flush" in case 7 is library-specific; a full FTZ-mode study would compile with
  explicit denormal-mode flags and re-run, to map the gfx942 default vs forced
  modes — separate from this baseline.
