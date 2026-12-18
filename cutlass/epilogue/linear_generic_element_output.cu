/* demo-meta
{
  "id": "cutlass.epilogue.linear_generic_element_output",
  "learned": false,
  "title": "LinearCombinationGeneric::ElementOutput · 取得通用激活尾处理的输出类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationGeneric::ElementOutput": "公开缩放和激活完成后写入的元素类型."
  },
  "knowledge_points": [
    "选择 FP32 计算与 FP16 输出, 核对通用激活和 SiLU 别名都暴露 FP16 输出类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.linear_generic",
    "cutlass.epilogue.linear_combination_silu",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>
#include <cutlass/epilogue/thread/linear_combination_silu.h>

int main() {
    using F16 = cutlass::half_t;
    using LinearCombinationGeneric = cutlass::epilogue::thread::LinearCombinationGeneric<
        cutlass::epilogue::thread::Identity, F16, 2, float, float>;
    using Silu = cutlass::epilogue::thread::LinearCombinationSilu<F16, 2, float, float>;
    static_assert(std::is_same_v<LinearCombinationGeneric::ElementOutput, F16>);
    static_assert(std::is_same_v<Silu::ElementOutput, F16>);
}
