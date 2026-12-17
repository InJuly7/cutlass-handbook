/* demo-meta
{
  "id": "cutlass.conv.make_coord",
  "learned": false,
  "title": "cutlass::make_Coord · 按参数数量生成坐标",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::make_Coord": "保持分量顺序，并按参数个数推导坐标的维数。"
  },
  "knowledge_points": [
    "构造三个分量的坐标，按输入顺序核对深度、高度和宽度。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/coord.h>

int main() {
    auto coord = cutlass::make_Coord(3, 5, 7);
    static_assert(decltype(coord)::kRank == 3);
    assert(coord[0] == 3 && coord[1] == 5 && coord[2] == 7);
}
