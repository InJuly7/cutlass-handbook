/* demo-meta
{
  "id": "cute.layout.is_layout",
  "learned": false,
  "title": "is_layout · 判断类型是否为 CuTe 布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_layout": "通过类型特征识别普通 Layout 和 ComposedLayout, 用于选择按布局或按元组解释的分支."
  },
  "knowledge_points": [
    "用数值相同的形状和布局比较类型判断, 并核对复合布局和顶层 const 对结果的影响."
  ],
  "prerequisites": [
    "cute.layout.composed_layout",
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/layout_composed.hpp>

int main() {
    using namespace cute;
    constexpr auto dims = make_shape(_2{}, _3{});
    auto mapping = make_layout(dims);
    auto chained = ComposedLayout{make_layout(_8{}), _1{}, mapping};
    static_assert(!is_layout<decltype(dims)>::value);
    static_assert(is_layout<decltype(mapping)>::value);
    static_assert(is_layout<decltype(chained)>::value);
    static_assert(!is_layout<decltype(mapping) const>::value);
}
