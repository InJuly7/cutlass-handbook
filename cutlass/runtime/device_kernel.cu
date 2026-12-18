/* demo-meta
{
  "id": "cutlass.runtime.device_kernel",
  "learned": false,
  "title": "device_kernel · 从 CUTLASS Operator 生成 CUDA 入口",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device_kernel": "把 Params 及动态共享内存传给可调用的 Operator."
  },
  "knowledge_points": [
    "一个 warp 通过动态共享内存交换数据, 验证传进的 Params 和共享内存可用."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/device_kernel.h>

struct Exchange {
    static constexpr int MaxThreadsPerBlock = 32;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    struct Params {
        int* output;
        int base;
    };

    __device__ void operator()(Params const& args, char* storage) const {
        auto* lanes = reinterpret_cast<int*>(storage);
        int lane = threadIdx.x;
        lanes[lane] = args.base + lane;
        __syncwarp();
        args.output[lane] = lanes[lane ^ 1];
    }
};

int main() {
    int* values;
    auto result = cudaMallocManaged(&values, 32 * sizeof(int));
    assert(result == cudaSuccess);
    cutlass::device_kernel<Exchange><<<1, 32, 32 * sizeof(int)>>>(Exchange::Params{values, 11});
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(values[i] == 11 + (i ^ 1));
    result = cudaFree(values);
    assert(result == cudaSuccess);
}
