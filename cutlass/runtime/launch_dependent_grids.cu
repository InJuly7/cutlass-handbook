/* demo-meta
{
  "id": "cutlass.runtime.launch_dependent_grids",
  "learned": false,
  "title": "launch_dependent_grids - 在生产者内发出依赖启动信号",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "launch_dependent_grids": "给运行时发出允许后继网格提前启动的提示. 调度时机由运行时决定."
  },
  "knowledge_points": [
    "生产者提前发出信号. 后继使用 CUDA 的依赖同步, 并逐个核对一个 warp 的输出."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/arch/grid_dependency_control.h>

__global__ void produce(int* values) {
    int i = threadIdx.x;
    cutlass::arch::launch_dependent_grids();
    values[i] = 3 * i;
}

__global__ void consume(int* values) {
    int i = threadIdx.x;
    int bias = i + 1;
    cudaGridDependencySynchronize();
    values[i] += bias;
}

int main() {
    int* values;
    auto status = cudaMallocManaged(&values, 32 * sizeof(int));
    assert(status == cudaSuccess);

    produce<<<1, 32>>>(values);
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(32);
    config.attrs = &attribute;
    config.numAttrs = 1;
    status = cudaLaunchKernelEx(&config, consume, values);
    assert(status == cudaSuccess);

    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(values[i] == 4 * i + 1);
    status = cudaFree(values);
    assert(status == cudaSuccess);
}
