/* demo-meta
{
  "id": "cute.layout.flat_product",
  "learned": false,
  "title": "flat_product · 把块内模式与块间模式展开到同一层",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "flat_product": "把块内模式与块间模式展开到同一层"
  },
  "knowledge_points": [
    "按两个轴复制 2×2 的块，验证结果有四个顶层模式，每个顶层模式分别表示块内或块间坐标。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.make_layout",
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
    constexpr auto flat = flat_product(block,tiler);
    static_assert(rank(flat) == 4 && size(flat) == 16);
    static_assert(flat(1,1,0,0) == 3);
    static_assert(flat(0,0,1,1) == 12);
}
