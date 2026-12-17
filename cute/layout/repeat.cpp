/* demo-meta
{
  "id": "cute.layout.repeat",
  "learned": false,
  "title": "repeat · 构造若干相同元素",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "repeat": "构造若干相同元素"
  },
  "knowledge_points": [
    "传入一个值并在编译期指定数量. 验证三份值与长度为零的结果."
  ],
  "prerequisites": [
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/algorithm/tuple_algorithms.hpp>

int main() {
    auto three = cute::repeat<3>(9);
    assert(cute::get<0>(three) == 9 && cute::get<1>(three) == 9 && cute::get<2>(three) == 9);
    static_assert(std::is_same_v<decltype(cute::repeat<0>(9)), decltype(cute::make_tuple())>);
}
