# Running an LLVM Pass on a HIP Program (AMD gfx942, ROCm 7.2.4)

Verified on OACISS `odyssey` (4× MI300A, `gfx942`), ROCm 7.2.4, AMD clang 22.0.0.

This documents how to intercept a HIP program's compilation with an LLVM IR
pass: build the pass, split HIP compilation open at the IR stage, run the pass,
and read the result. It also explains the two flags that confuse everyone:
`--cuda-device-only` and `--offload-arch`.

---

## 0. The flags that look wrong but aren't

### `--cuda-device-only` on a HIP program
HIP and CUDA share clang's *same* offload compilation machinery. The driver was
built for CUDA first; HIP reuses it. So the flag that selects "emit only the
device half of the compilation" kept its original CUDA name even for HIP.

- `-x hip` sets the **language** to HIP. This is what makes it a HIP compile.
- `--cuda-device-only` selects **which half** to emit: device only (not host).
  It does NOT mean "compile CUDA." Think of it as `--device-only` with a legacy
  name.

Newer clang accepts the language-neutral synonyms `--offload-device-only` /
`--offload-host-only`. If they work on your ROCm clang, prefer them in scripts
for clarity. `--cuda-device-only` is the always-available spelling.

### `--offload-arch=gfx942`
This is the genuinely AMD-specific flag and the analogue of CUDA's
`--cuda-gpu-arch=sm_80`. It names the **GPU target** the device code is built
for:

| GPU            | `--offload-arch` | Node (OACISS) |
|----------------|------------------|---------------|
| MI300A         | `gfx942`         | odyssey       |
| MI200 / MI210  | `gfx90a`         | gilgamesh / illyad |
| MI100          | `gfx908`         | —             |
| A100 (NVIDIA)  | `sm_80` (via `--cuda-gpu-arch`) | athena |

It selects the instruction set, available intrinsics, and target features
(sramecc, xnack). Not optional. Make it a shell variable so one script serves
multiple nodes:

```bash
GPU_ARCH=gfx942     # odyssey; use gfx90a on gilgamesh
```

---

## 1. Build the pass plugin

For a single-file pass, skip CMake — one clang command, built with **ROCm's own
clang** so the plugin is ABI-compatible with ROCm's `opt`:

```bash
LLVM=/opt/rocm-7.2.4/lib/llvm
$LLVM/bin/clang++ -fPIC -shared -I$LLVM/include \
    pass/amd_explore.cpp -o build/AmdExplore.so
```

Why ROCm's clang and not the Cray `cc`/`CC` wrappers or a system compiler: a
pass plugin is `dlopen`ed by `opt`, so the plugin and `opt` must come from the
same LLVM. On this Cray system, CMake auto-detects CrayClang 20 unless told
otherwise — another reason the one-liner (which names `$LLVM/bin/clang++`
explicitly) is simpler than CMake for a single file.

If/when the pass becomes multi-file, switch to CMake but force the compiler:
```bash
cmake -DCMAKE_C_COMPILER=$LLVM/bin/clang \
      -DCMAKE_CXX_COMPILER=$LLVM/bin/clang++ \
      -DLLVM_DIR=$LLVM/lib/cmake/llvm ..
```

---

## 2. The interception pipeline

The core idea: **a pass operates on LLVM IR, not on HIP source.** Intercepting
means stopping compilation at the IR stage, running the pass, then (for real
instrumentation) continuing. `hipcc` hides all stages; to insert a pass you
drive them yourself.

```
HIP source (.cpp/.hip)
      |  clang -x hip --cuda-device-only --offload-arch=gfx942 -emit-llvm
      v
device LLVM IR (.bc)   <-- THE INTERCEPTION POINT
      |  opt -load-pass-plugin=...  -passes="your-pass"
      v
(explorer: prints, discards)   OR   (real pass: instrumented .bc continues)
```

### Step A — build the pass (see §1)

### Step B — HIP source → device LLVM IR
```bash
LLVM=/opt/rocm-7.2.4/lib/llvm
GPU_ARCH=gfx942

$LLVM/bin/clang++ -O0 -g --offload-arch=$GPU_ARCH --cuda-device-only \
    -x hip -emit-llvm -c test/explore_me.cpp -o test/explore_me.dev.bc
```
- `-O0` keeps FP ops un-folded (no fma contraction, no vectorization) so the
  IR maps cleanly to source.
- `-g` carries `DILocation` so the pass can report file:line.
- `-emit-llvm -c` stops at bitcode instead of going to GPU ISA.
- The `nodiscard` warnings about `hipMalloc` return values are harmless for an
  exploration build.

### Step C — run the pass
```bash
$LLVM/bin/opt -load-pass-plugin=build/AmdExplore.so \
    -passes="amd-explore" test/explore_me.dev.bc -o /dev/null
```
The pass prints to **stderr**, so output appears in the terminal. `-o /dev/null`
because a read-only pass changes nothing. (For the real instrumenting pass, use
`-o instrumented.bc` and feed that forward to codegen.)

### Step D — normalized IR (what the real pass should see)
At `-O0`, `__device__` helpers and HIP-header math wrappers sit behind `call`s.
Normalize first, then run the pass on the result:
```bash
$LLVM/bin/opt -passes="always-inline,function(mem2reg,instcombine)" \
    test/explore_me.dev.bc -o test/explore_me.preopt.bc
$LLVM/bin/opt -load-pass-plugin=build/AmdExplore.so \
    -passes="amd-explore" test/explore_me.preopt.bc -o /dev/null
```

### Read the IR yourself (optional but recommended while learning)
```bash
$LLVM/bin/llvm-dis test/explore_me.dev.bc -o test/explore_me.dev.ll
less test/explore_me.dev.ll
```

---

## 3. What the gfx942 IR actually looks like (observed)

From running the explorer on `explore_me.cpp`:

- **Kernels** carry calling convention **91 = `AMDGPU_KERNEL`**. Plain
  `__device__` functions are conv **0**. This is how kernel detection works on
  AMD (no metadata annotation needed, unlike older NVPTX).
- **Plain arithmetic** lowers to native IR: `fadd`/`fsub`/`fmul`/`fdiv`
  on `float`/`double`, attributed to the correct source line.
- **Math functions split by destination:**
  - `sqrt(x)` → `call llvm.sqrt.f64`  (native LLVM intrinsic)
  - `fma(...)` → `call llvm.fma.f64`   (native LLVM intrinsic)
  - `logb(x)` → `__ocml_logb_f64`      (OCML device-library call)
  A PaFEx collector must match BOTH the `llvm.*` intrinsics and the `__ocml_*`
  names. (The existing collector already does.)
- **Math-call source locations point into the HIP headers**
  (`__clang_hip_math.h:NNNN`), not the user kernel line, because those functions
  are inline wrappers. For meaningful attribution the real pass should walk the
  `DILocation` inlined-at chain back to the kernel call site rather than taking
  the leaf location.
- **ROCm device-library functions leak into the module**: `__ockl_get_local_id`,
  `__ockl_hostcall_internal`, etc., pulled in by `threadIdx`/`hipMalloc`
  machinery. These contain many `llvm.amdgcn.*` intrinsics
  (`workitem.id`, `mbcnt`, `readfirstlane`, `ballot`, `s.sleep`, `s.sendmsg`) —
  **none of which are FP operations.** The real pass's `isLibraryInternal`
  filter skips `__ockl_/__ocml_/__oclc_` bodies, so these are correctly ignored;
  only the explorer (deliberately broad) lists them.

### Caveat found: always-inline did not inline `helper`
`with_helper` reported 0 FP ops even after `always-inline`, meaning `helper`'s
ops did not move into the kernel. At `-O0` clang marks functions `optnone`,
which blocks inlining. Fix when building the real pipeline:
```bash
# add to the Step B clang command:
-Xclang -disable-O0-optnone
```
Then `always-inline` (and `mem2reg`/`instcombine`) can do their job, matching
the CUDA-side preopt behavior. Verify by re-running the explorer and confirming
`with_helper` then shows `helper`'s FP ops inlined.

---

## 4. One-shot script

```bash
#!/bin/bash
# explore.sh <hip_source.cpp>
set -euo pipefail
LLVM=/opt/rocm-7.2.4/lib/llvm
GPU_ARCH=${GPU_ARCH:-gfx942}
SRC="${1:?usage: explore.sh <hip source>}"
BASE=$(basename "${SRC%.*}")
OUT=build

# build pass if missing
[ -f $OUT/AmdExplore.so ] || \
  $LLVM/bin/clang++ -fPIC -shared -I$LLVM/include pass/amd_explore.cpp -o $OUT/AmdExplore.so

# source -> device IR (optnone disabled so preopt can inline)
$LLVM/bin/clang++ -O0 -g -Xclang -disable-O0-optnone \
    --offload-arch=$GPU_ARCH --cuda-device-only \
    -x hip -emit-llvm -c "$SRC" -o $OUT/$BASE.dev.bc

echo "===== RAW -O0 IR ====="
$LLVM/bin/opt -load-pass-plugin=$OUT/AmdExplore.so \
    -passes="amd-explore" $OUT/$BASE.dev.bc -o /dev/null

echo "===== NORMALIZED IR ====="
$LLVM/bin/opt -passes="always-inline,function(mem2reg,instcombine)" \
    $OUT/$BASE.dev.bc -o $OUT/$BASE.preopt.bc
$LLVM/bin/opt -load-pass-plugin=$OUT/AmdExplore.so \
    -passes="amd-explore" $OUT/$BASE.preopt.bc -o /dev/null
```

---

## 5. How this maps to the real PaFEx pipeline

The explorer stops at "print." The real instrumenting pass continues:

1. `clang -x hip --offload-arch=gfx942 --cuda-device-only -emit-llvm` → device IR
2. `llvm-link` the ROCm device libs if needed (OCML), as libdevice on CUDA
3. preopt (`always-inline,mem2reg,instcombine`, with `-disable-O0-optnone`)
4. `opt -load-pass-plugin=DevicePass.so -passes=fp-exception -o instrumented.bc`
5. device IR → GPU code object (`clang`/`llc` + `clang-offload-bundler`,
   the AMD analogue of `ptxas`/`fatbinary`)
6. host side compiled separately with the host pass, then linked

Steps 1–4 are what this document covers and what the explorer validates. Steps
5–6 are the AMD pipeline script (next phase), the HIP sibling of
`run_single_tu.sh`.
