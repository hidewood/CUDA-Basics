/*
 * 文件名: 10_check_dimension.cu
 * 文件中文名: CUDA 配置维度与内建变量打印示例
 * 作者: hidewood
 */

#include <stdio.h>
#include <cuda_runtime.h>

__global__ void check()
{
    printf("blockDim.x = %d blockDim.y = %d blockDim.z = %d\n", blockDim.x, blockDim.y, blockDim.z);
    printf("gridDim.x = %d gridDim.y = %d gridDim.z = %d\n", gridDim.x, gridDim.y, gridDim.z);
    printf("blockIdx.x = %d, threadIdx.x = %d\n", blockIdx.x, threadIdx.x);
}

int main()
{
    dim3 block(3);
    dim3 grid(2);

    printf("grid.x = %d grid.y = %d grid.z = %d\n", grid.x, grid.y, grid.z);
    printf("block.x = %d block.y = %d block.z = %d\n", block.x, block.y, block.z);

    check<<<grid, block>>>();
    cudaDeviceSynchronize();
    return 0;
}
