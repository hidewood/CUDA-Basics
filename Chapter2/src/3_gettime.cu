#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define CHECK(call)                                                        \
    do                                                                     \
    {                                                                      \
        const cudaError_t error = call;                                    \
        if (error != cudaSuccess)                                          \
        {                                                                  \
            fprintf(stderr, "ERROR: %s:%d, code:%d, reason:%s\n",          \
                    __FILE__, __LINE__, error, cudaGetErrorString(error)); \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

double cpuSecond()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double)tp.tv_sec + (double)tp.tv_usec * 1e-6;
}

void initialData(float *data, int size)
{
    for (int i = 0; i < size; i++)
        data[i] = (float)(rand() & 0xFF) / 10.0f;
}

void sumArraysHost(const float *a, const float *b, float *res, int N)
{
    for (int i = 0; i < N; i++)
        res[i] = a[i] + b[i];
}

void checkResult(const float *hostRef, const float *gpuRef, int N)
{
    const double epsilon = 1.0e-6;

    for (int i = 0; i < N; i++)
    {
        if (fabs(hostRef[i] - gpuRef[i]) > epsilon)
        {
            printf("Results do not match at index %d: host %f gpu %f\n",
                   i, hostRef[i], gpuRef[i]);
            return;
        }
    }

    printf("Check result success!\n");
}

__global__ void sumArraysGPU(const float *a, const float *b, float *res, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        res[i] = a[i] + b[i];
}

int main()
{
    int nElem = 1 << 24;
    size_t nBytes = nElem * sizeof(float);

    float *a_h = (float *)malloc(nBytes);
    float *b_h = (float *)malloc(nBytes);
    float *hostRef = (float *)malloc(nBytes);
    float *gpuRef = (float *)malloc(nBytes);

    if (a_h == NULL || b_h == NULL || hostRef == NULL || gpuRef == NULL)
    {
        fprintf(stderr, "Failed to allocate host memory\n");
        free(a_h);
        free(b_h);
        free(hostRef);
        free(gpuRef);
        return EXIT_FAILURE;
    }

    initialData(a_h, nElem);
    initialData(b_h, nElem);

    double iStart = cpuSecond();
    sumArraysHost(a_h, b_h, hostRef, nElem);
    double iElaps = cpuSecond() - iStart;
    printf("sumArraysHost elapsed %f sec\n", iElaps);

    float *a_d = NULL;
    float *b_d = NULL;
    float *res_d = NULL;

    CHECK(cudaMalloc((void **)&a_d, nBytes));
    CHECK(cudaMalloc((void **)&b_d, nBytes));
    CHECK(cudaMalloc((void **)&res_d, nBytes));

    CHECK(cudaMemcpy(a_d, a_h, nBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b_d, b_h, nBytes, cudaMemcpyHostToDevice));

    int blockSize = 256;
    dim3 block(blockSize);
    dim3 grid((nElem + block.x - 1) / block.x);

    printf("grid.x %u block.x %u\n", grid.x, block.x);

    iStart = cpuSecond();
    sumArraysGPU<<<grid, block>>>(a_d, b_d, res_d, nElem);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    iElaps = cpuSecond() - iStart;
    printf("sumArraysGPU elapsed %f sec\n", iElaps);

    CHECK(cudaMemcpy(gpuRef, res_d, nBytes, cudaMemcpyDeviceToHost));
    checkResult(hostRef, gpuRef, nElem);

    CHECK(cudaFree(a_d));
    CHECK(cudaFree(b_d));
    CHECK(cudaFree(res_d));

    free(a_h);
    free(b_h);
    free(hostRef);
    free(gpuRef);

    CHECK(cudaDeviceReset());

    return 0;
}
