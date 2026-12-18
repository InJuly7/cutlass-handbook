/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_scaling_absmax_element_compute",
  "learned": false,
  "title": "LinearCombinationGenericWithScalingAndAbsMax::ElementCompute · 取得尾处理计算类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGenericWithScalingAndAbsMax::ElementCompute": "读取缩放与激活的计算类型."
  },
  "knowledge_points": [
    "用 FP8 输出、FP64 累加和 FP32 计算, 核对运算类型由计算参数决定."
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
    static_assert(std::is_same_v<LinearCombinationGenericWithScalingAndAbsMax::ElementCompute, float>);
}
