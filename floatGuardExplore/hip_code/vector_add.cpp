#include <hip/hip_runtime.h>
#include <iostream>

__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements){
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i<numElements){
        C[i] = A[i] + B[i];
    }
}

int main(){
    int numElements = 50000;
    size_t size = numElements * sizeof(float);

    // Allocating host memory
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);

    // Initialize inputs
    for (int i = 0; i < numElements; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    // Allocate Device (GPU) memory
    float *d_A, *d_B, *d_C;
    hipMalloc((void **)&d_A, size);
    hipMalloc((void **)&d_B, size);
    hipMalloc((void **)&d_C, size);

    // Copy data from Host to Device
    hipMemcpy(d_A, h_A, size, hipMemcpyHostToDevice);
    hipMemcpy(d_B, h_B, size, hipMemcpyHostToDevice);

    // Launch the Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
    
    // Note the CUDA-style launch syntax works in HIP too!
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    
    // Wait for GPU to finish
    hipDeviceSynchronize();

    // Copy result back to Host
    hipMemcpy(h_C, d_C, size, hipMemcpyDeviceToHost);

    // Verify result
    if (h_C[0] == 3.0f) {
        std::cout << "Success! Vector addition completed." << std::endl;
    } else {
        std::cout << "Error: computation incorrect." << std::endl;
    }

    // Free memory
    hipFree(d_A); hipFree(d_B); hipFree(d_C);
    free(h_A); free(h_B); free(h_C);

    return 0;
}