/* demo-meta
{
  "id": "cutlass.numeric.reciprocal_approximate_ftz",
  "learned": false,
  "title": "cutlass::reciprocal_approximate_ftz · 在倒数计算中将非正规输入置零",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reciprocal_approximate_ftz": "在倒数计算中将非正规输入置零"
  },
  "knowledge_points": [
    "一个 warp 校验最小正非正规 FP32 输入返回正无穷，并对同一数组的普通输入核对 1/4。"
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
    const Pair x{__uint_as_float(1),4.f};
    const auto v=cutlass::reciprocal_approximate_ftz<Pair>{}(x);
    assert(isinf(v[0]) && v[0]>0.f);
    assert(fabsf(v[1]-0.25f)<0.000002f);
}

int main() {
    verify<<<1,32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
