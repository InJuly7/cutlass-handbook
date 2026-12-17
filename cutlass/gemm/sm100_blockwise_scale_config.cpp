/* demo-meta
{
  "id": "cutlass.gemm.sm100_blockwise_scale_config",
  "learned": false,
  "title": "Sm100BlockwiseScaleConfig · 推导分块缩放布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100BlockwiseScaleConfig": "为 A 的 M/K 和 B 的 N/K 坐标分别设置缩放粒度."
  },
  "knowledge_points": [
    "同一缩放分块内坐标映射到同一地址. 跨 M、N、K 分块或切换批次后核对缩放地址变化."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/detail/blockwise_scale_layout.hpp>

int main() {
    using Scale = cutlass::detail::Sm100BlockwiseScaleConfig<32, 64, 128>;
    auto problem = cute::make_shape(64, 128, 256, 2);
    auto a = Scale::tile_atom_to_shape_SFA(problem);
    auto b = Scale::tile_atom_to_shape_SFB(problem);
    assert(a(0, 0, 0) == a(31, 127, 0));
    assert(b(0, 0, 0) == b(63, 127, 0));
    assert(a(32, 0, 0) == 1 && b(64, 0, 0) == 1);
    assert(a(0, 128, 0) == 2 && b(0, 128, 0) == 2);
    assert(a(0, 0, 1) == 4 && b(0, 0, 1) == 4);
}
