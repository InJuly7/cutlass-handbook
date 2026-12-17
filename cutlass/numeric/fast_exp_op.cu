/* demo-meta
{
  "id": "cutlass.numeric.fast_exp_op",
  "learned": false,
  "title": "cutlass::fast_exp_op · 逐槽计算片段中的指数函数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::fast_exp_op": "逐槽计算片段中的指数函数"
  },
  "knowledge_points": [
    "一个 warp 核对长度为 3 的 FP16 片段。前两项进入两个半精度元素的路径，第三项验证奇数尾部。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.numeric.half_t"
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
#include <cutlass/fast_math.h>

__global__ void verify() {
    using H = cutlass::half_t;
    cutlass::Array<H,3> x{};
    x[0]=H(0.f);
    x[1]=H(1.f);
    x[2]=H(-1.f);
    const auto out=cutlass::fast_exp_op<cutlass::Array<H,3>>{}(x);
    assert(float(out[0])==1.f);
    assert(fabsf(float(out[1])-2.7182818f)<0.002f);
    assert(fabsf(float(out[2])-0.3678794f)<0.002f);
}

int main() {
    verify<<<1,32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
