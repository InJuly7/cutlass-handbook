/* demo-meta
{
  "id": "cute.layout.composed_layout",
  "learned": false,
  "title": "ComposedLayout · 保留含偏移的两层映射",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ComposedLayout": "显式保存外层映射、偏移和内层布局. 坐标经内层映射后加偏移, 再交给外层."
  },
  "knowledge_points": [
    "验证非零偏移进入外层之前的求值顺序, 并核对逻辑形状来自内层."
  ],
  "prerequisites": [
    "cute.layout.composition",
    "cute.layout.make_layout",
    "cute.layout.rank",
    "cute.layout.size"
  ]
}
*/
#include <cute/layout_composed.hpp>

int main() {
    using namespace cute;
    constexpr auto outer = make_layout(_8{}, _2{});
    constexpr auto inner = make_layout(make_shape(_2{}, _2{}), make_stride(_1{}, _3{}));
    constexpr auto chained = ComposedLayout{outer, _2{}, inner};
    static_assert(rank(chained) == 2 && size(chained) == 4);
    static_assert(chained(_0{}, _0{}) == 4);
    static_assert(chained(_1{}, _1{}) == 12);
}
