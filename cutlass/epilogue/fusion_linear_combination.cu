/* demo-meta
{
  "id": "cutlass.epilogue.fusion_linear_combination",
  "learned": false,
  "title": "fusion::LinearCombination · 指定融合尾处理的线性组合",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fusion::LinearCombination": "为构建器描述 alpha × 乘加结果 + beta × 原输出的融合操作及元素类型."
  },
  "knowledge_points": [
    "检查输出采用 half, 计算采用 float. 参数的实际数值由尾处理调用时提供."
  ],
  "prerequisites": [
    "cutlass.epilogue.sm90_evt",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

int main() {
    using Op = cutlass::epilogue::fusion::LinearCombination<cutlass::half_t, float>;
    static_assert(std::is_same_v<Op::ElementOutput, cutlass::half_t>);
    static_assert(std::is_same_v<Op::ElementCompute, float>);
}
