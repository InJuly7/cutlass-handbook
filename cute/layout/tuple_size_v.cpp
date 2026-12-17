/* demo-meta
{
  "id": "cute.layout.tuple_size_v",
  "learned": false,
  "title": "cute::tuple_size_v · 把元组元素个数用作编译期整数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::tuple_size_v": "把元组元素个数用作编译期整数"
  },
  "knowledge_points": [
    "用四个顶层元素验证可以在跳过前两个元素后构造长度为二的数组。嵌套元素只占一个位置。"
  ],
  "prerequisites": [
    "cute.layout.tuple_size",
    "cute.layout.make_tuple",
    "cute.layout.int"
  ]
}
*/
#include <array>
#include <cute/container/tuple.hpp>
#include <cute/layout.hpp>

int main() {
    using Inputs = decltype(cute::make_tuple(cute::_1{}, 7, cute::make_tuple(1, 2), cute::_3{}));
    constexpr auto count = cute::tuple_size_v<Inputs>;
    static_assert(count == 4);
    constexpr std::array<int, count - 2> tail{9, 3};
    static_assert(tail[0] == 9 && tail[1] == 3);
}
