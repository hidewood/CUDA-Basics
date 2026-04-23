/*
 * 文件名: 11_test.cu
 * 文件中文名: CUDA 线程索引输出测试示例
 * 作者: hidewood
 */

#include <stdio.h>
#include <cuda_runtime.h>

__global__ void check(void) {
    printf("threadIdx.x = %d threadIdx.y = %d threadIdx.z = %d\n", threadIdx.x, threadIdx.y, threadIdx.z);
}


int main()
{
    printf("Program start...\n");
    dim3 block(3);  // 每个块中有3个线程
    dim3 grid(2);   // 每个网格有两个块
    // 最后打印出来的形式应该是 2 * 3

    check<<<grid, block>>>();
    cudaDeviceSynchronize();

    printf("Program end...\n");

    return 0;
}
