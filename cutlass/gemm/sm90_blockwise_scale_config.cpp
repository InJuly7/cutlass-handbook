/* demo-meta
{
  "id": "cutlass.gemm.sm90_blockwise_scale_config",
  "learned": false,
  "title": "Sm90BlockwiseScaleConfig · 配置 Hopper 块尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm90BlockwiseScaleConfig": "分别设定 A 的 M 粒度、B 的 N 粒度和两者共有的 K 粒度"
  },
  "knowledge_points": [
    "M/N 粒度分别为 32/64，K 粒度为 128。在同一分组内地址相同，跨分组后改变。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/blockwise_scale_layout.hpp>

int main() {
    using Scale = cutlass::detail::Sm90BlockwiseScaleConfig<32, 64, 128>;
    auto shape = cute::make_shape(64, 128, 256, 2);
    auto a = Scale::tile_atom_to_shape_SFA(shape);
    auto b = Scale::tile_atom_to_shape_SFB(shape);
    assert(a(31, 127, 0) == 0 && b(63, 127, 0) == 0);
    assert(a(32, 0, 0) == 1 && b(64, 0, 0) == 1);
    assert(a(0, 128, 0) == 2 && b(0, 128, 0) == 2);
}
