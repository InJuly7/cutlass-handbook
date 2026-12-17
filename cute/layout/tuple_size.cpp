/* demo-meta
{
  "id": "cute.layout.tuple_size",
  "learned": false,
  "title": "cute::tuple_size · 读取元组类型的顶层元素个数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::tuple_size": "读取元组类型的顶层元素个数"
  },
  "knowledge_points": [
    "检查嵌套 Shape 的顶层元素数，核对 ::value 与整型常量对象的转换结果。"
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.int"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    using NestedShape = decltype(cute::make_shape(cute::_1{}, cute::make_shape(cute::_2{}, cute::_3{})));
    using Arity = cute::tuple_size<NestedShape>;
    static_assert(Arity::value == 2);
    constexpr int count = Arity{};
    static_assert(count == 2);
}
