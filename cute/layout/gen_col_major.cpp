/* demo-meta
{
  "id": "cute.layout.gen_col_major",
  "learned": false,
  "title": "GenColMajor · 列主序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GenColMajor": "为形状生成首轴连续的紧凑步长"
  },
  "knowledge_points": [
    "3×4 的步长是 (1,3), 坐标 (1,2) 落在偏移 7."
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
    constexpr auto layout = make_layout(make_shape(_3{}, _4{}), GenColMajor{});
    static_assert(stride<0>(layout) == 1);
    static_assert(stride<1>(layout) == 3);
    static_assert(layout(1, 2) == 7);
}
