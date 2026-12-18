/* demo-meta
{
  "id": "cutlass.runtime.wait_on_dependent_grids",
  "learned": false,
  "title": "wait_on_dependent_grids - 在消费数据前等待依赖网格",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "wait_on_dependent_grids": "允许启用提前启动的后继网格在访问全局数据前等待前驱完成."
  },
  "knowledge_points": [
    "后继先算 lane 对应的偏移, 然后等待依赖网格再读取生产者写入的 32 个值."
  ],
  "prerequisites": [
    "cutlass.runtime.launch_dependent_grids"
  ]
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
    cutlass::arch::wait_on_dependent_grids();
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
