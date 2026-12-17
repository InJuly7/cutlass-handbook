/* demo-meta
{
  "id": "cutlass.conv.conv_problem_shape",
  "learned": false,
  "title": "ConvProblemShape · 描述任意空间秩的卷积并计算张量边界",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ConvProblemShape": "描述任意空间秩的卷积并计算张量边界"
  },
  "knowledge_points": [
    "二维输入为 N=2、H=7、W=9，使用两轴步幅 2。检查输出张量的 P=4、Q=5 和 K=16。"
  ],
  "prerequisites": [
    "cutlass.conv.mode",
    "cutlass.conv.operator"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/convnd_problem_shape.hpp>

int main() {
    using Op = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kFprop,2>;
    Op p(cutlass::conv::Mode::kCrossCorrelation,
         {2,7,9,8}, {16,3,3,8}, {1,1}, {1,1}, {2,2}, {1,1}, 1);
    assert(p.shape_C[0]==2 && p.shape_C[1]==4 && p.shape_C[2]==5 && p.shape_C[3]==16);
}
