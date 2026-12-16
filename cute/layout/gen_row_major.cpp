/* demo-meta
{
  "id": "cute.layout.gen_row_major",
  "learned": false,
  "title": "GenRowMajor · 行主序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GenRowMajor": "为形状生成末轴连续的紧凑步长"
  },
  "knowledge_points": [
    "3×4 的步长是 (4,1), 坐标 (1,2) 落在偏移 6."
  ],
  "prerequisites": [
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto layout = make_layout(make_shape(_3{}, _4{}), GenRowMajor{});
    static_assert(stride<0>(layout) == 4);
    static_assert(stride<1>(layout) == 1);
    static_assert(layout(1, 2) == 6);
}
