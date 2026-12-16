/* demo-meta
{
  "id": "cutlass.conv.implicit_problem_size",
  "learned": false,
  "title": "implicit_gemm_problem_size · 换算卷积对应的矩阵尺寸",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "implicit_gemm_problem_size": "按卷积计算方向把问题的逻辑轴折叠为 GEMM 的 M、N、K."
  },
  "knowledge_points": [
    "前向例子中 M=N批次×P×Q=40, N=8 个输出通道, K=3×3×4=36."
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.conv.operator",
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/conv/conv2d_problem_size.h>

using namespace cute;

int main() {
    cutlass::conv::Conv2dProblemSize p(
        {2,7,9,4}, {8,3,3,4}, {1,1,1,1}, {2,2}, {1,1},
        cutlass::conv::Mode::kCrossCorrelation);
    auto dims = cutlass::conv::implicit_gemm_problem_size(cutlass::conv::Operator::kFprop, p);
    assert(dims.m() == 40 && dims.n() == 8 && dims.k() == 36);
}
