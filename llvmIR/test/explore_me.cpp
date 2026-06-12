#include <hip/hip_runtime.h>
#include <cstdio>

// --- Kernel 1: plain arithmetic. Expect fadd/fsub/fmul/fdiv (float + double). ---
__global__ void arith(float *f, double *d) {
    int i = threadIdx.x;
    f[i] = f[i] + 1.0f;       // fadd
    f[i] = f[i] - 0.5f;       // fsub
    f[i] = f[i] * 2.0f;       // fmul
    f[i] = f[i] / 3.0f;       // fdiv
    d[i] = d[i] * d[i] + 1.0; // fmul + fadd (may contract to fma at -O>0)
}

// --- Kernel 2: math-library calls. Expect OCML calls or llvm.sqrt/intrinsics. ---
__global__ void mathlib(double *d) {
    int i = threadIdx.x;
    d[i] = sqrt(d[i]);        // -> __ocml_sqrt_f64 or llvm.sqrt.f64
    d[i] = logb(d[i]);        // -> __ocml_logb_f64 (the divzero-on-0 case)
    d[i] = fma(d[i], 2.0, 1.0); // -> llvm.fma.f64 or __ocml_fma_f64
}

// --- Kernel 3: a __device__ helper, to see inlining behavior. ---
__device__ double helper(double x) {
    return x * x - 2.0 * x;   // FP ops live here, behind a call at -O0
}
__global__ void with_helper(double *d) {
    int i = threadIdx.x;
    d[i] = helper(d[i]);      // at -O0: a `call`; after always-inline: ops inline here
}

// --- Kernel 4: a non-kernel device function that the explorer should also catch. ---
__device__ float device_only(float a, float b) {
    return a / b;             // fdiv inside a [device fn], not a [KERNEL]
}
__global__ void caller(float *f) {
    int i = threadIdx.x;
    f[i] = device_only(f[i], 2.0f);
}

int main() {
    const int N = 64;
    float  *df; double *dd;
    hipMalloc(&df, N * sizeof(float));
    hipMalloc(&dd, N * sizeof(double));

    arith<<<1, N>>>(df, dd);
    mathlib<<<1, N>>>(dd);
    with_helper<<<1, N>>>(dd);
    caller<<<1, N>>>(df);
    hipDeviceSynchronize();

    hipFree(df); hipFree(dd);
    printf("explore_me: ran 4 kernels\n");
    return 0;
}

/*
=============================================================================
BUILD + EXPLORE PIPELINE  (run on odyssey, gfx942)
=============================================================================
LLVM=/opt/rocm-7.2.4/lib/llvm

# (0) build the explorer pass once (no CMake needed for a single file):
$LLVM/bin/clang++ -fPIC -shared -I$LLVM/include \
    ../pass/amd_explore.cpp -o ../build/AmdExplore.so

# (1) HIP source -> device LLVM IR (gfx942), -O0 + -g for source locations:
$LLVM/bin/clang++ -O0 -g --offload-arch=gfx942 --cuda-device-only \
    -x hip -emit-llvm -c explore_me.hip -o explore_me.dev.bc

# (2) run the explorer on the RAW -O0 IR (see calls/helpers un-inlined):
$LLVM/bin/opt -load-pass-plugin=../build/AmdExplore.so \
    -passes="amd-explore" explore_me.dev.bc -o /dev/null

# (3) normalize (inline helpers, promote allocas), THEN explore again
#     to see how the picture changes — this is what the real pass sees:
$LLVM/bin/opt -passes="always-inline,function(mem2reg,instcombine)" \
    explore_me.dev.bc -o explore_me.preopt.bc
$LLVM/bin/opt -load-pass-plugin=../build/AmdExplore.so \
    -passes="amd-explore" explore_me.preopt.bc -o /dev/null

# (optional) read the IR yourself in text form:
$LLVM/bin/llvm-dis explore_me.dev.bc -o explore_me.dev.ll
=============================================================================
*/
