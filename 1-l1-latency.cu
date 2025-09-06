#include <cuda.h>
#include <iostream>

#define checkCudaErrors(val) check_cuda((val), #val, __FILE__, __LINE__)
void check_cuda(cudaError_t result, const char *const func,
                const char *const file, int const line)
{
    if (result)
    {
        std::cerr << "CUDA error = " << static_cast<unsigned int>(result) << " at "
                  << file << ":" << line << " '" << func << "' \n";
        cudaDeviceReset();
        exit(99);
    }
}

#define CHK(X)             \
    if (X != CUDA_SUCCESS) \
    printf("CUDA error %d at %d\n", (int)X, __LINE__)

const char *ptx_code = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry mem_latency (
  .param .u64 param_1,
  .param .u64 param_2,
  .param .u64 array_1,
  .param .u64 array_2 
)
{
    .reg .u64 %r<3>;
    .reg .f32 %rf<7>;
    .reg .u64 %rd<7>;
    .reg .u32 %r_low<3>;
     
    ld.param.u64 %rd1, [param_1];
    ld.param.u64 %rd2, [param_2];
    ld.param.u64 %rd3, [array_1];
    ld.param.u64 %rd4, [array_2];
    mov.u64 %r1, %clock64;
    ld.global.ca.f32 %rf2, [%rd3];
    ld.global.ca.f32 %rf1, [%rd4];
    ld.global.ca.f32 %rf3, [%rd1];
    add.f32 %rf2, %rf2, %rf1;
    add.f32 %rf2, %rf3, %rf4;
    //ld.global.f32 %rf2, [%rd3];
    mov.u64 %r2, %clock64;
    // To test for L2 cache hit!
    // Gotta fool the compiler
    // Load a zero!
    ld.global.ca.u64 %rd6, [%rd4];
    add.u64 %rd5, %rd6, %rd4;
    mov.u64 %r1, %clock64;
    ld.global.ca.f32 %rf2, [%rd5];
    // Do an add so that we make sure 
    // that the load instruction has completed
    // clock should be a sync, but I have seen some
    // weird behavior.
    add.f32 %rf2, %rf2, %rf1;
    mov.u64 %r2, %clock64;
    add.f32 %rf1, %rf1, %rf2;
    add.f32 %rf1, %rf1, %rf3;
    add.f32 %rf1, %rf1, %rf4;
    // mov.u64 %r1, %clock64;
    st.global.f32 [%rd4], %rf2;
    // mov.u64 %r2, %clock64;
    st.global.u64 [%rd1], %r1;
    st.global.u64 [%rd2], %r2;
    // Exit the kernel
    ret;
}
)";

int main()
{
    CUdevice cuDevice;
    CUcontext cuContext;
    CUmodule cuModule;
    CUfunction mem_latency;

    // Initialize CUDA
    checkCudaErrors(cudaFree(0));
    CHK(cuInit(0));

    // Get the first CUDA device
    CHK(cuDeviceGet(&cuDevice, 0));
    CHK(cuCtxCreate(&cuContext, 0, cuDevice));

    // Load the PTX code
    CHK(cuModuleLoadDataEx(&cuModule, ptx_code, 0, 0, 0));
    CHK(cuModuleGetFunction(&mem_latency, cuModule, "mem_latency"));

    std::cout << sizeof(unsigned long) << std::endl;
    std::cout << "here" << std::endl;

    // Allocate memory on the device to store start and end times
    unsigned long *d_time_start, *d_time_end;
    float *array_1, *array_2;
    cudaMalloc(&d_time_start, sizeof(unsigned long));
    cudaMalloc(&d_time_end, sizeof(unsigned long));
    cudaMalloc(&array_1, sizeof(float) * 60);
    cudaMalloc(&array_2, sizeof(float) * 60);

    unsigned zero = 0;
    cudaMemcpy(&zero, array_2, sizeof(unsigned), cudaMemcpyHostToDevice);

    std::cout << "here" << std::endl;

    // Launch the kernel
    void *args[] = {&d_time_start, &d_time_end, &array_1, &array_2};
    CHK(cuLaunchKernel(mem_latency, 1, 1, 1, 1, 1, 1, 0, 0, args, 0));
    cudaDeviceSynchronize();

    std::cout << "here" << std::endl;

    // Copy results back to the host
    unsigned long h_time_start, h_time_end;
    float result;
    cudaMemcpy(&h_time_start, d_time_start, sizeof(unsigned long),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_time_end, d_time_end, sizeof(unsigned long),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(&result, array_1, sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << h_time_start << std::endl;
    std::cout << h_time_end << std::endl;
    std::cout << "result = " << result << std::endl;

    // Calculate and print the latency
    unsigned long long latency = h_time_end - h_time_start - 2;
    std::cout << "latency=" << latency << std::endl;

    // Clean up
    (cudaFree(d_time_start));
    (cudaFree(d_time_end));
    (cuModuleUnload(cuModule));
    (cuCtxDestroy(cuContext));

    return 0;
}