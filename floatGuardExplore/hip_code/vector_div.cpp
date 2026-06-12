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

// Device function to read the hardware TRAPSTS register using AMD inline assembly
__device__ uint32_t read_trapsts() {
    uint32_t trapsts;
    // s_getreg_b32 reads a hardware register into a scalar register ("=s")
    asm volatile ("s_getreg_b32 %0, hwreg(HW_REG_TRAPSTS)" : "=s"(trapsts));
    return trapsts;
}

__global__ void trigger_div_by_zero(const float *A, const float *B, uint32_t *trap_flags) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    // 1. UNMASK EXCEPTIONS IN THE MODE REGISTER
    // We read the current MODE, enable the exception bits (Bits 12-17), and write it back
    asm volatile (
        "s_getreg_b32 s0, hwreg(HW_REG_MODE)\n\t"
        "s_or_b32 s0, s0, 0x003F0000\n\t"      // Set EXCP_EN bits
        "s_setreg_b32 hwreg(HW_REG_MODE), s0"
        ::: "s0"
    );

    // 2. Perform the division
    float result = A[i] / B[i]; 
    
    // 3. Read the Trap Status register
    uint32_t trapsts;
    asm volatile ("s_getreg_b32 %0, hwreg(HW_REG_TRAPSTS)" : "=s"(trapsts));
    trap_flags[i] = trapsts;
    
    if (result == 42.0f) { trap_flags[i] = 0; }
}

int main() {
    int numElements = 64; // Exactly one AMD wavefront
    size_t size = numElements * sizeof(float);
    size_t flag_size = numElements * sizeof(uint32_t);

    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    uint32_t *h_flags = (uint32_t *)malloc(flag_size);

    for (int i = 0; i < numElements; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 0.0f; // This will cause a divide-by-zero!
    }

    float *d_A, *d_B;
    uint32_t *d_flags;
    HIP_CHECK(hipMalloc(&d_A, size));
    HIP_CHECK(hipMalloc(&d_B, size));
    HIP_CHECK(hipMalloc(&d_flags, flag_size));

    HIP_CHECK(hipMemcpy(d_A, h_A, size, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B, size, hipMemcpyHostToDevice));

    // Launch exactly one block of 64 threads (one wavefront)
    trigger_div_by_zero<<<1, 64>>>(d_A, d_B, d_flags);
    
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_flags, d_flags, flag_size, hipMemcpyDeviceToHost));

    // Check the flags from the first thread
    std::cout << "Raw TRAPSTS Register Value: " << h_flags[0] << std::endl;
    
    // Bit 2 (0x04) is the Divide-By-Zero flag
    if (h_flags[0] & (1 << 2)) {
         std::cout << "SUCCESS: Hardware caught the Divide-by-Zero exception!" << std::endl;
    }

    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_B)); HIP_CHECK(hipFree(d_flags));
    free(h_A); free(h_B); free(h_flags);

    return 0;
}