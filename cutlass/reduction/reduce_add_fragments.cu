/* demo-meta
{
  "id": "cutlass.reduction.reduce_add_fragments",
  "learned": false,
  "title": "ReduceAdd · 将低精度片段转换后加到高精度累加器",
  "standard": "c++17",
  "section": "cutlass/reduction",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ReduceAdd": "将低精度片段转换后加到高精度累加器"
  },
  "knowledge_points": [
    "一个 warp 为每个线程构造不同的累加器，核对 FP16 输入片段映射到 FP32 后逐元素相加。"
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/reduction/thread/reduction_operators.h>

__global__ void verify() {
    using Op = cutlass::reduction::thread::ReduceAdd<float,cutlass::half_t,2>;
    const Op::FragmentAccumulator seed{float(threadIdx.x),3.f};
    Op::FragmentElement values{};
    values[0]=cutlass::half_t(0.5f);
    values[1]=cutlass::half_t(-1.5f);
    const auto result=Op{}(seed,values);
    assert(result[0]==float(threadIdx.x)+0.5f && result[1]==1.5f);
}

int main() {
    verify<<<1,32>>>();
    auto status=cudaDeviceSynchronize();
    assert(status==cudaSuccess);
}
