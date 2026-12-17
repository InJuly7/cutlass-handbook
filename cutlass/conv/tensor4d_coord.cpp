/* demo-meta
{
  "id": "cutlass.conv.tensor4d_coord",
  "learned": false,
  "title": "Tensor4DCoord · 用名称读取 NHWC 坐标",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DCoord": "保存 N、H、W、C 四个维度, 按批次、高度、宽度、通道访问."
  },
  "knowledge_points": [
    "形状为 2×4×5×3, 宽度为 5, 通道数为 3."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/tensor_coord.h>

using namespace cute;

int main() {
    cutlass::Tensor4DCoord p(2,4,5,3);
    assert(p.n() == 2 && p.h() == 4 && p.w() == 5 && p.c() == 3);
}
