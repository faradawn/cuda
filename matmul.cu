#include <stdio.h>
#include <iostream>
#include <cuda_runtime.h>
#include <algorithm>

__global__ void kernel(float *a, float *b, float *c, int N){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // printf("row %d col %d\n", row, col);
    if(row >= N || col >= N) return;

    float sum = 0;
    for(int k = 0; k < N; k++){
        sum += a[row * N + k] * b[k * N + col];
    }

    c[row * N + col] = sum;
}

int main(){
    int N = 1024;
    int size = N * N * sizeof(float);
    
    // Timing variables
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    clock_t cpu_start, cpu_end;
    
    // Allocate host memory dynamically based on N
    float *h_A = new float[N * N];
    float *h_B = new float[N * N];
    float *h_C = new float[N * N];
    
    // Initialize matrix A with all 1s
    for(int i = 0; i < N * N; i++) {
        h_A[i] = 1.0f;
    }
    
    // Initialize matrix B with all 0s
    for(int i = 0; i < N * N; i++) {
        h_B[i] = 0.0f;
    }
    
    // Initialize result matrix C with zeros
    for(int i = 0; i < N * N; i++) {
        h_C[i] = 0.0f;
    }

    float *a, *b, *c;

    cudaMalloc(&a, size);
    cudaMalloc(&b, size);
    cudaMalloc(&c, size);

    cudaMemcpy(a, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(b, h_B, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);  // Optimized for 1024x1024
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Start GPU timing
    cudaEventRecord(start);
    
    kernel<<<blocksPerGrid, threadsPerBlock>>>(a, b, c, N);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    cudaMemcpy(h_C, c, size, cudaMemcpyDeviceToHost);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    
    printf("Matrix size: %dx%d\n", N, N);
    printf("GPU execution time: %.3f ms\n", gpu_time);
    // Verify result (should be all zeros since B is all zeros)
    printf("\nFirst few elements of result matrix C:\n");
    for (int i = 0; i < min(5, N); i++) {
        for (int j = 0; j < min(5, N); j++) {
            printf("%.0f ", h_C[i * N + j]);
        }
        printf("\n");
    }
    
    // Cleanup
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    
    // Cleanup host memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    
    // Cleanup timing events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}