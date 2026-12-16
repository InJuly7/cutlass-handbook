/* demo-meta
{
  "id": "cute.layout.layout_right",
  "learned": false,
  "title": "LayoutRight · 末轴连续的紧凑布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "LayoutRight": "为 make_layout 选择末轴连续的步长, 与 GenRowMajor 为同一类型."
  },
  "knowledge_points": [
    "3×4 的坐标 (1,2) 对应偏移 6."
  ],
  "prerequisites": [
    "cute.layout.gen_row_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    static_assert(std::is_same_v<LayoutRight, GenRowMajor>);
    constexpr auto matrix = make_layout(make_shape(3, 4), LayoutRight{});
    static_assert(matrix(1, 2) == 6);
}
