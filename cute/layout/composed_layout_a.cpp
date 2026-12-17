/* demo-meta
{
  "id": "cute.layout.composed_layout_a",
  "learned": false,
  "title": "layout_a · 从复合布局取出外层映射",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "layout_a": "返回 ComposedLayout 保存的外层布局, 可独立用于类型推导或坐标映射."
  },
  "knowledge_points": [
    "比较单独的外层映射与完整复合映射的结果."
  ],
  "prerequisites": [
    "cute.layout.composed_layout"
  ]
}
*/
#include <cute/layout_composed.hpp>

int main() {
    using namespace cute;
    constexpr auto outer = make_layout(_8{}, _2{});
    constexpr auto inner = make_layout(_3{}, _1{});
    constexpr auto chained = ComposedLayout{outer, _2{}, inner};
    constexpr auto part = chained.layout_a();
    static_assert(size(part) == 8);
    static_assert(part(_1{}) == 2);
    static_assert(chained(_1{}) == 6);
}
