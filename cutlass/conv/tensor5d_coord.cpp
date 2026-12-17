/* demo-meta
{
  "id": "cutlass.conv.tensor5d_coord",
  "learned": false,
  "title": "Tensor5DCoord · 表示 NDHWC 坐标",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Tensor5DCoord": "依次存储批次、深度、高度、宽度和通道，允许通过命名访问器读取或更新各维。"
  },
  "knowledge_points": [
    "改变深度后核对其位于第 2 个坐标分量，其余维度保持原值。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/tensor_coord.h>

int main() {
    cutlass::Tensor5DCoord point{1, 2, 3, 4, 5};
    point.d() += 7;
    assert(point[1] == 9 && point.d() == 9);
    assert(point.n() == 1 && point.h() == 3 && point.w() == 4 && point.c() == 5);
}
