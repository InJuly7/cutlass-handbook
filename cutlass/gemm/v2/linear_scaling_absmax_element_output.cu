/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_scaling_absmax_element_output",
  "learned": false,
  "title": "LinearCombinationGenericWithScalingAndAbsMax::ElementOutput · 取得尾处理主输出类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGenericWithScalingAndAbsMax::ElementOutput": "读取 D 矩阵的元素类型."
  },
  "knowledge_points": [
    "用 FP8 主输出、FP16 辅助输出和 FP32 累加, 核对读取的是主输出类型."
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
    using LinearCombinationGenericWithScalingAndAbsMax = OutputOp<float, float>;
    static_assert(std::is_same_v<LinearCombinationGenericWithScalingAndAbsMax::ElementOutput, F8>);
}
