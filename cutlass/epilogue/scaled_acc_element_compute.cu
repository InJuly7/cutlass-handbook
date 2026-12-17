/* demo-meta
{
  "id": "cutlass.epilogue.scaled_acc_element_compute",
  "learned": false,
  "title": "ScaledAcc::ElementCompute · 取得融合尾处理的计算类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledAcc::ElementCompute": "读取融合算术的计算类型"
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
    static_assert(std::is_same_v<ScaledAcc::ElementCompute, float>);
    static_assert(std::is_same_v<Sum::ElementCompute, float>);
}
