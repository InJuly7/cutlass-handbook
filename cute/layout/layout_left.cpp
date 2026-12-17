/* demo-meta
{
  "id": "cute.layout.layout_left",
  "learned": false,
  "title": "LayoutLeft · 首轴连续的紧凑布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "LayoutLeft": "为 make_layout 选择首轴连续的步长, 与 GenColMajor 为同一类型."
  },
  "knowledge_points": [
    "3×4 的坐标 (1,2) 对应偏移 7."
  ],
  "prerequisites": [
    "cute.layout.gen_col_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    static_assert(std::is_same_v<LayoutLeft, GenColMajor>);
    constexpr auto matrix = make_layout(make_shape(3, 4), LayoutLeft{});
    static_assert(matrix(1, 2) == 7);
}
