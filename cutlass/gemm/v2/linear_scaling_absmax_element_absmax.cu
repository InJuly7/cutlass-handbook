/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_scaling_absmax_element_absmax",
  "learned": false,
  "title": "LinearCombinationGenericWithScalingAndAbsMax::ElementAbsmax · 取得最大绝对值统计类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGenericWithScalingAndAbsMax::ElementAbsmax": "读取接收最大绝对值的类型."
  },
  "knowledge_points": [
    "分别使用 FP32 和 FP64 累加, 核对两种配置都以 float 存储绝对最大值."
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
    static_assert(std::is_same_v<LinearCombinationGenericWithScalingAndAbsMax::ElementAbsmax, float>);
    static_assert(std::is_same_v<OutputOp<float, float>::ElementAbsmax, float>);
}
