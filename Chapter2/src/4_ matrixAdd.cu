#include <stdio.h>
#include <cuda_runtime.h>

__global__ void sumMatrix(float* MatA, float* MatB, float* MatC, int nx, int ny)
{
    int ix = threadIdx.x + blockDim.x * blockIdx.x;
    int iy = threadIdx.y + blockDim.y * blockIdx.y;
    int idx = ix + iy * nx;
    if (ix < nx && iy < ny) 
    {
        MatC[idx] = MatA[idx] + MatB[idx];
    }
}