/* demo-meta
{
  "id": "cute.util.tuple_seq",
  "learned": false,
  "title": "tuple_seq · 由三元素元组类型推导索引序列, 不读取元组值",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tuple_seq": "由三元素元组类型推导索引序列, 不读取元组值"
  },
  "knowledge_points": [
    "由三元素元组类型推导索引序列, 不读取元组值."
  ],
  "prerequisites": [
    "cute.util.make_seq",
    "cute.layout.make_tuple"
  ]
}
*/
#include <cute/container/tuple.hpp>
#include <type_traits>

int main() {
    using Input = decltype(cute::make_tuple(0, 0.f, char(0)));
    static_assert(std::is_same_v<cute::tuple_seq<Input>, cute::make_seq<3>>);
}
