/* demo-meta
{
  "id": "cute.layout.rank_v",
  "learned": false,
  "title": "rank_v · 从类型读取顶层模式数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "rank_v": "以编译期变量模板返回形状、步长或布局的顶层 rank."
  },
  "knowledge_points": [
    "两层嵌套形状在顶层只有两个模式, 动态轴长度不影响 rank."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    using namespace cute;
    using Nested = decltype(make_shape(make_shape(_3{}, 4), _5{}));
    constexpr auto mapping = make_layout(Nested{});
    static_assert(rank_v<Nested> == 2);
    static_assert(rank_v<decltype(mapping)> == 2);
}
