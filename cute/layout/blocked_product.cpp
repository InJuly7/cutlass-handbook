/* demo-meta
{
  "id": "cute.layout.blocked_product",
  "learned": false,
  "title": "blocked_product · 按轴保留块内与块间坐标的层次",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "blocked_product": "按轴保留块内与块间坐标的层次"
  },
  "knowledge_points": [
    "重复 2×2 的块，结果仍为两个顶层轴。每个轴同时含块内和块索引，验证一处非零坐标。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.make_layout",
    "cute.layout.make_tuple",
    "cute.layout.rank",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto block = make_layout(Shape<_2,_2>{});
    constexpr auto tiler = make_layout(Shape<_2,_2>{});
    constexpr auto blocked = blocked_product(block,tiler);
    static_assert(rank(blocked) == 2 && rank<0>(blocked) == 2 && rank<1>(blocked) == 2);
    static_assert(size(blocked) == 16);
    constexpr auto last = make_tuple(make_tuple(1,1),make_tuple(1,1));
    static_assert(blocked(last) == 15);
}
