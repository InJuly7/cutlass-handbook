/* demo-meta
{
  "id": "cute.layout.size_v",
  "learned": false,
  "title": "size_v · 从静态类型取得元素总数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "size_v": "把静态形状或布局的逻辑大小作为编译期变量模板公开."
  },
  "knowledge_points": [
    "用嵌套形状验证三个叶子维度连乘, 用带空隙布局验证大小仍按逻辑元素计数."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    using namespace cute;
    constexpr auto dims = make_shape(make_shape(_2{}, _3{}), _4{});
    constexpr auto mapping = make_layout(make_shape(_2{}, _3{}), make_stride(_1{}, _8{}));
    static_assert(size_v<decltype(dims)> == 24);
    static_assert(size_v<decltype(mapping)> == 6);
}
