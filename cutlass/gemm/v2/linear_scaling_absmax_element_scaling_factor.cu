/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_scaling_absmax_element_scaling_factor",
  "learned": false,
  "title": "LinearCombinationGenericWithScalingAndAbsMax::ElementScalingFactor · 取得尾处理缩放系数类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGenericWithScalingAndAbsMax::ElementScalingFactor": "用累加器类型存储缩放系数."
  },
  "knowledge_points": [
    "核对 FP32 累加实例的缩放系数为 float. 改用 double 累加并保留 float 计算, 核对缩放系数随累加类型改变."
  ],
  "prerequisites": [
    "cutlass.gemm.v2.linear_scaling_absmax",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic_with_scaling.h>

using F8 = cutlass::float_e4m3_t;

template<class Accumulator, class Compute>
using OutputOp = cutlass::epilogue::thread::LinearCombinationGenericWithScalingAndAbsMax<
    cutlass::epilogue::thread::ReLu, F8, cutlass::half_t, 8, Accumulator, Compute>;

int main() {
    using LinearCombinationGenericWithScalingAndAbsMax = OutputOp<double, float>;
    static_assert(std::is_same_v<LinearCombinationGenericWithScalingAndAbsMax::ElementScalingFactor, double>);
    static_assert(std::is_same_v<OutputOp<float, float>::ElementScalingFactor, float>);
}
