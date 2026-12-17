/* demo-meta
{
  "id": "cutlass.numeric.reciprocal_approximate",
  "learned": false,
  "title": "cutlass::reciprocal_approximate · 在 GPU 上逐元素估算倒数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reciprocal_approximate": "在 GPU 上逐元素估算倒数"
  },
  "knowledge_points": [
    "用一个 warp 比较两个浮点元素的近似倒数和除法参考值。对负元素同时检查符号。"
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/array.h>

__global__ void verify() {
    using Pair = cutlass::Array<float,2>;
    const float a=float(threadIdx.x+2);
    const Pair values{a,-3.f};
    const auto result=cutlass::reciprocal_approximate<Pair>{}(values);
    assert(fabsf(result[0]-1.f/a)<0.000002f);
    assert(fabsf(result[1]+1.f/3.f)<0.000002f);
}

int main() {
    verify<<<1,32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
