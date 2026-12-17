/* demo-meta
{
  "id": "cute.layout.logical_product",
  "learned": false,
  "title": "logical_product · 将基础布局按互补偏移复制到多个块",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "logical_product": "将基础布局按互补偏移复制到多个块"
  },
  "knowledge_points": [
    "两个块里的元素都保持步长 2。互补偏移 1 填入第一个块留下的空位。"
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto block = make_layout(_2{},_2{});
    constexpr auto tiler = make_layout(_2{});
    constexpr auto combined = logical_product(block,tiler);
    static_assert(combined(0,0) == 0 && combined(1,0) == 2);
    static_assert(combined(0,1) == 1 && combined(1,1) == 3);
}
