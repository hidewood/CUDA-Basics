/*
 * 文件名: 0_hello_world.cu
 * 文件中文名: CUDA Hello World 入门示例
 * 作者: hidewood
 */

#include <stdio.h>

__global__ void hello_world(void)
{
	printf("GPU: Hello world\n");
}

int main(int argc, char ** argv)
{

	printf("CPU: Hello world\n");
	hello_world<<<1, 10>>>();
	cudaDeviceReset();
	
	return 0;
}
