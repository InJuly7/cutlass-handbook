/* demo-meta
{
  "id": "cute.layout.composed_layout_b",
  "learned": false,
  "title": "layout_b · 从复合布局取出内层映射",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "layout_b": "返回 ComposedLayout 保存的内层布局, 可独立用于类型推导或坐标映射."
  },
  "knowledge_points": [
    "比较单独的内层映射与完整复合映射的结果."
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
    constexpr auto part = chained.layout_b();
    static_assert(size(part) == 3);
    static_assert(part(_1{}) == 1);
    static_assert(chained(_1{}) == 6);
}
