#include <hip/hip_runtime.h>
#include <iostream>

#define HIP_CHECK(command) { \
    hipError_t status = command; \
    if (status != hipSuccess) { \
        std::cerr << "HIP Error: " << hipGetErrorString(status) \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

__global__ void trigger_div_by_zero(const float *A, const float *B, uint32_t *trap_flags, float *C) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // 1. Perform the division (Vector ALU)
    float result = A[i] / B[i]; 
    
    // 2. Read TRAPSTS, but force the compiler to wait for 'result' to be calculated
    uint32_t trapsts;
    asm volatile (
        "s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)\n\t" // Ensure memory and pipelines are synced
        "s_getreg_b32 %0, hwreg(HW_REG_TRAPSTS)" 
        : "=s"(trapsts) 
        : "v"(result) // <--- THIS is the magic. It forces dependency on the division!
    );
    
    trap_flags[i] = trapsts;
    C[i] = result; // Write it out so the compiler doesn't optimize it away
}

int main() {
    int numElements = 64; 
    size_t size = numElements * sizeof(float);

    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);
    uint32_t *h_flags = (uint32_t *)malloc(numElements * sizeof(uint32_t));

    for (int i = 0; i < numElements; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 0.0f; // Divide by zero trigger
    }

    float *d_A, *d_B, *d_C;
    uint32_t *d_flags;
    HIP_CHECK(hipMalloc(&d_A, size));
    HIP_CHECK(hipMalloc(&d_B, size));
    HIP_CHECK(hipMalloc(&d_C, size));
    HIP_CHECK(hipMalloc(&d_flags, numElements * sizeof(uint32_t)));

    HIP_CHECK(hipMemcpy(d_A, h_A, size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B, size, hipMemcpyHostToDevice));

    trigger_div_by_zero<<<1, 64>>>(d_A, d_B, d_flags, d_C);
    
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_flags, d_flags, numElements * sizeof(uint32_t), hipMemcpyDeviceToHost));

    std::cout << "Raw TRAPSTS Register Value: " << h_flags[0] << std::endl;
    
    // Check Bit 2 (Divide-by-zero)
    if (h_flags[0] & (1 << 2)) {
         std::cout << "SUCCESS: Hardware silently flagged the Divide-by-Zero!" << std::endl;
    }

    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_B)); HIP_CHECK(hipFree(d_C)); HIP_CHECK(hipFree(d_flags));
    free(h_A); free(h_B); free(h_C); free(h_flags);

    return 0;
}