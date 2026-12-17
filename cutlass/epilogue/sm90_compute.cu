/* demo-meta
{
  "id": "cutlass.epilogue.sm90_compute",
  "learned": false,
  "title": "Sm90Compute · 描述逐元素计算",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90Compute": "用运算类型、输出类型、计算类型和舍入方式定义计算节点"
  },
  "knowledge_points": [
    "乘法节点不需要单独存放标量."
  ],
  "prerequisites": [
    "cutlass.epilogue.round_style",
    "cutlass.epilogue.multiplies"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cutlass::epilogue::fusion;
constexpr auto rounding = cutlass::FloatRoundStyle::round_to_nearest;

int main() {
    using Multiply = Sm90Compute<cutlass::multiplies, float, float, rounding>;
    static_assert(std::is_empty_v<Multiply::Arguments>);
}
