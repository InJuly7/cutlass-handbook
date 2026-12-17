/* demo-meta
{
  "id": "cute.layout.evenly_divides",
  "learned": false,
  "title": "cute::evenly_divides · 检查完整 tile 是否恰好铺满",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::evenly_divides": "检查形状的各轴能否按给定 tile 形状整除。"
  },
  "knowledge_points": [
    "相同的 4 × 3 tile 可恰好覆盖 8 × 12，遇到 8 × 10 时有尾块。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/layout.hpp>

int main() {
    constexpr auto block = cute::make_shape(cute::_4{}, cute::_3{});
    constexpr auto exact = cute::make_shape(cute::_8{}, cute::_12{});
    constexpr auto residue = cute::make_shape(cute::_8{}, cute::_10{});
    static_assert(cute::evenly_divides(exact, block));
    static_assert(!cute::evenly_divides(residue, block));
}
