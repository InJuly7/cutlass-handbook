/* demo-meta
{
  "id": "cutlass.conv.conv_tensor_rank",
  "learned": false,
  "title": "RankT · 从空间维度得到卷积操作数的张量秩",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RankT": "从空间维度得到卷积操作数的张量秩"
  },
  "knowledge_points": [
    "二维卷积张量秩为 4，三维卷积张量秩为 5。两者都包含 batch 或输出通道，以及输入通道维度。"
  ],
  "prerequisites": [
    "cutlass.conv.conv_problem_shape",
    "cutlass.conv.operator"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/convnd_problem_shape.hpp>

int main() {
    using Op = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kDgrad,2>;
    using Volumetric = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kDgrad,3>;
    static_assert(Op::RankT==4 && Volumetric::RankT==5);
}
