#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

// Pass a dummy output pointer so the compiler can't optimize the math away
__global__ void test_hardware_registers(float* dummy_out) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid == 0) {
        uint32_t trapsts_pre, trapsts_post;
        uint32_t zero = 0;

        // 1. CLEAR the register. The "memory" clobber prevents compiler reordering.
        asm volatile("s_setreg_b32 hwreg(2, 0, 7), %0" : : "s"(zero) : "memory");
        
        // Give the hardware 4 cycles to apply the register change
        asm volatile("s_nop 4");

        // 2. Read TRAPSTS Before
        asm volatile("s_getreg_b32 %0, hwreg(2)" : "=s"(trapsts_pre) : : "memory");

        // 3. The Math (No need for volatile here if we write to global memory)
        float a = 1.0f;
        float b = 0.0f;
        float c = a / b;

        // 4. Force the math to execute by writing it to global memory
        dummy_out[0] = c;

        // 5. HARDWARE BARRIER: Force the Scalar unit to wait for all Vector and Memory 
        // operations to finish before moving on.
        asm volatile("s_waitcnt 0" : : : "memory");

        // 6. Read TRAPSTS After
        asm volatile("s_getreg_b32 %0, hwreg(2)" : "=s"(trapsts_post) : : "memory");

        // Print the results
        printf("--- AMD Hardware Register Test ---\n");
        printf("TRAPSTS (Before)   : 0x%08X\n", trapsts_pre);
        printf("TRAPSTS (After)    : 0x%08X\n", trapsts_post);
        
        uint32_t exceptions = trapsts_post & 0x7F;
        printf("Latched Exceptions : 0x%02X\n", exceptions);
    }
}

int main() {
    printf("Launching kernel...\n");
    
    // Allocate a tiny piece of device memory to force the math to execute
    float* d_dummy_out;
    hipMalloc(&d_dummy_out, sizeof(float));
    
    // Launch 1 block with 64 threads
    test_hardware_registers<<<1, 64>>>(d_dummy_out);
    
    // Silence the compiler warning by explicitly casting to void
    (void)hipDeviceSynchronize();
    
    hipFree(d_dummy_out);
    return 0;
}