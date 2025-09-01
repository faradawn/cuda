#include <stdio.h>
#include <iostream>
#include <cuda_runtime.h>

__global__ void kernel(float *a, float *b, float *c, int N){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    printf("row %d col %d\n", row, col);
    if(row >= N || col >= N) return;

    float sum = 0;
    for(int k = 0; k < N; k++){
        sum += a[row * N + k] * b[k * N + col];
    }

    c[row * N + col] = sum;
}

int main(){
    int N = 5;
    int size = 5 * 5 * sizeof(float);
    float h_A[25] = {1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        11, 12, 13, 14, 15,
        16, 17, 18, 19, 20,
        21, 22, 23, 24, 25};
    
    float h_B[25] = {1, 0, 0, 0, 0,
        0, 1, 0, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 0, 1, 0,
        0, 0, 0, 0, 1};  // Identity for simplicity; C should equal A
    float h_C[25] = {0};  // Result

    float *a, *b, *c;

    cudaMalloc(&a, size);
    cudaMalloc(&b, size);
    cudaMalloc(&c, size);

    cudaMemcpy(a, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(b, h_B, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(4,4);
    dim3 blocksPerThread(2,2);

    kernel<<<threadsPerBlock, blocksPerThread>>>(a, b, c, N);

    cudaMemcpy(h_C, c, size, cudaMemcpyDeviceToHost);

    printf("Matrix C (should match A):\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.0f ", h_C[i * N + j]);
        }
        printf("\n");
    }
    
    // Cleanup
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    
    return 0;
}