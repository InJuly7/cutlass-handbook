/* demo-meta
{
  "id": "cutlass.epilogue.scaled_acc_element_scalar",
  "learned": false,
  "title": "ScaledAcc::ElementScalar · 取得融合尾处理的缩放系数类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledAcc::ElementScalar": "读取 alpha 和 beta 的标量类型"
  },
  "knowledge_points": [
    "用 half 输出、float 计算和 double 缩放的配置, 检查 ScaledAcc 与派生的融合 LinearCombination 暴露同一类型.",
    "省略系数类型时, 检查 ElementScalar 默认为计算类型 float."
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
    static_assert(std::is_same_v<ScaledAcc::ElementScalar, double>);
    static_assert(std::is_same_v<Sum::ElementScalar, double>);
    using Default = fusion::LinearCombination<cutlass::half_t, float>;
    static_assert(std::is_same_v<Default::ElementScalar, float>);
}
