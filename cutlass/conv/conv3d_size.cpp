/* demo-meta
{
  "id": "cutlass.conv.conv3d_size",
  "learned": false,
  "title": "Conv3dProblemSize · 绑定三维卷积尺寸",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Conv3dProblemSize": "使用 NDHWC 输入、KTRSC 滤波器和 NZPQK 输出定义三维卷积，深度具有单独的填充、步幅和膨胀。"
  },
  "knowledge_points": [
    "核对输入深度 5、滤波器深度 3、深度填充 1、深度步幅 2 对应输出深度 3。"
  ],
  "prerequisites": [
    "cutlass.conv.tensor5d_coord",
    "cutlass.conv.make_coord",
    "cutlass.conv.conv2d_size"
  ]
}
*/
#include <cassert>
#include <cutlass/conv/conv3d_problem_size.h>

int main() {
    cutlass::Tensor5DCoord x{2, 5, 4, 6, 3}, w{7, 3, 1, 1, 3}, y{2, 3, 4, 6, 7};
    cutlass::conv::Conv3dProblemSize problem(x, w,
        cutlass::make_Coord(1, 0, 0), cutlass::make_Coord(2, 1, 1), cutlass::make_Coord(1, 1, 1), y);
    assert(problem.D == 5 && problem.T == 3 && problem.Z == 3);
    assert(problem.pad_d == 1 && problem.stride_d == 2 && problem.dilation_d == 1);
    assert(problem.P == 4 && problem.Q == 6 && problem.C == 3 && problem.K == 7);
}
