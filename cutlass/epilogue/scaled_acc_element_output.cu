/* demo-meta
{
  "id": "cutlass.epilogue.scaled_acc_element_output",
  "learned": false,
  "title": "ScaledAcc::ElementOutput · 取得融合尾处理的输出元素类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledAcc::ElementOutput": "读取融合操作写入的元素类型"
  },
  "knowledge_points": [
    "用 half 输出、float 计算和 double 缩放的配置, 检查 ScaledAcc 与派生的融合 LinearCombination 暴露同一类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.scaled_acc",
    "cutlass.epilogue.fusion_linear_combination",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/epilogue/fusion/operations.hpp>

namespace fusion = cutlass::epilogue::fusion;

int main() {
    using ScaledAcc = fusion::ScaledAcc<cutlass::half_t, float, double>;
    using Sum = fusion::LinearCombination<cutlass::half_t, float, cutlass::half_t, double>;
    static_assert(std::is_same_v<ScaledAcc::ElementOutput, cutlass::half_t>);
    static_assert(std::is_same_v<Sum::ElementOutput, cutlass::half_t>);
}
