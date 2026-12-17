/* demo-meta
{
  "id": "cute.layout.product_each",
  "learned": false,
  "title": "cute::product_each · 把嵌套形状每个顶层轴压成长度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::product_each": "分别求每个顶层轴的叶子乘积，保留顶层轴数。"
  },
  "knowledge_points": [
    "把 ((2, 3), (4, 5)) 的两个顶层轴转换成 (6, 20)。"
  ],
  "prerequisites": [
    "cute.layout.product"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto a = cute::make_shape(cute::_2{}, cute::_3{});
    constexpr auto b = cute::make_shape(cute::_4{}, cute::_5{});
    constexpr auto extent = cute::make_shape(a, b);
    constexpr auto totals = cute::product_each(extent);
    static_assert(totals == cute::make_shape(cute::_6{}, cute::Int<20>{}));
}
