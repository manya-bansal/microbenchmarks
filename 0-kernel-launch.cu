#include <cuda_runtime.h>
#include <stdio.h>

// Empty kernel
__global__ void empty_kernel()
{
}

int main()
{
    const int num_iterations = 1000;

    // Warm up
    for (int i = 0; i < 10; i++)
    {
        empty_kernel<<<1, 1>>>();
    }
    cudaDeviceSynchronize();

    // Create CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Benchmark kernel launches
    cudaEventRecord(start);

    for (int i = 0; i < num_iterations; i++)
    {
        empty_kernel<<<1, 1>>>();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // Calculate timing
    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    printf("Total time for %d kernel launches: %.3f ms\n", num_iterations, elapsed_ms);
    printf("Average kernel launch latency: %.3f μs\n", (elapsed_ms * 1000.0) / num_iterations);

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}