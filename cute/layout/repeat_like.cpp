/* demo-meta
{
  "id": "cute.layout.repeat_like",
  "learned": false,
  "title": "repeat_like · 保持嵌套结构并替换叶子",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "repeat_like": "沿给定整数元组的结构，把每个叶子替换成同一个指定值。"
  },
  "knowledge_points": [
    "保持 ((2, 3), 4) 的层级，并把所有叶子设为静态 1，得到可作为布局占位的 ((1, 1), 1)。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto extent = cute::make_shape(cute::make_shape(cute::_2{}, cute::_3{}), cute::_4{});
    constexpr auto repeated = cute::repeat_like(extent, cute::_1{});
    constexpr auto expected = cute::make_shape(cute::make_shape(cute::_1{}, cute::_1{}), cute::_1{});
    static_assert(repeated == expected);
}
