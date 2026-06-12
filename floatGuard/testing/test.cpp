#include "hip/hip_runtime.h"

__global__ void k_fp(int *mem, float a, float b) {
    float fret = a / b;
    *mem = (int)fret;
}

int main(int argc, char* argv[]) {
    int *mem;
    hipMalloc(&mem, 4);
    
    // Launching the kernel with b = 0.0f to trigger a divide-by-zero exception
    k_fp<<<1,1>>>(mem, 1.0f, 0.0f);
    hipDeviceSynchronize();
    
    return 0;
}