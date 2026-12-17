/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_scaling_absmax",
  "learned": false,
  "title": "LinearCombinationGenericWithScalingAndAbsMax · 配置带缩放和绝对最大值的 FP8 尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGenericWithScalingAndAbsMax": "配置带缩放和绝对最大值的 FP8 尾处理"
  },
  "knowledge_points": [
    "生成每次处理 8 个 FP8 输出元素的缩放尾处理，确认绝对最大值统计使用 FP32。"
  ],
  "prerequisites": [
    "cutlass.epilogue.relu",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/activation.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_generic_with_scaling.h>

using F8 = cutlass::float_e4m3_t;
using Act = cutlass::epilogue::thread::LinearCombinationGenericWithScalingAndAbsMax<
    cutlass::epilogue::thread::ReLu,F8,F8,8,float,float>;
int main() {
    static_assert(Act::kCount==8);
    static_assert(std::is_same_v<typename Act::ElementAbsmax,float>);
}
