/* demo-meta
{
  "id": "cutlass.conv.conv2d_size",
  "learned": false,
  "title": "Conv2dProblemSize · 从输入和滤波器计算输出尺寸",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Conv2dProblemSize": "用输入、滤波器、填充、步幅和膨胀描述卷积问题. 可在构造时推导输出高宽."
  },
  "knowledge_points": [
    "输入 7×9, 滤波器 3×3, 双侧各填 1, 步幅为 2. 输出为 4×5."
  ],
  "prerequisites": [
    "cutlass.conv.tensor4d_coord",
    "cutlass.layout.matrix_coord",
    "cutlass.conv.mode"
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
    assert(p.P == 4 && p.Q == 5 && p.N == 2 && p.K == 8);
}
