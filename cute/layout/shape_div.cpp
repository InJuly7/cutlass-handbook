/* demo-meta
{
  "id": "cute.layout.shape_div",
  "learned": false,
  "title": "cute::shape_div · 按轴除形状或折叠除数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::shape_div": "元组除元组时对应轴递归相除。元组除标量时将除数依次分配给各轴。"
  },
  "knowledge_points": [
    "核对 (8, 12) 除以 (2, 3) 得到 (4, 4)，除以 4 得到 (2, 12)。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto extent = cute::make_shape(cute::_8{}, cute::_12{});
    constexpr auto factors = cute::make_shape(cute::_2{}, cute::_3{});
    constexpr auto pairwise = cute::shape_div(extent, factors);
    constexpr auto across = cute::shape_div(extent, cute::_4{});
    static_assert(pairwise == cute::make_shape(cute::_4{}, cute::_4{}));
    static_assert(across == cute::make_shape(cute::_2{}, cute::_12{}));
}
