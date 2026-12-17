/* demo-meta
{
  "id": "cutlass.gemm.sm120_blockwise_scale_config",
  "learned": false,
  "title": "Sm120BlockwiseScaleConfig · 构造 SM120 分组缩放坐标",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm120BlockwiseScaleConfig": "为 A 和 B 分别设置沿 M 或 N 的缩放粒度，两者共用 K 分组宽度。"
  },
  "knowledge_points": [
    "使用 M 粒度 1、N 粒度 128、K 粒度 128，核对缩放地址在三个方向的复用及切换。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/detail/blockwise_scale_layout.hpp>

int main() {
    using Config = cutlass::detail::Sm120BlockwiseScaleConfig<1, 128, 128>;
    auto problem = cute::make_shape(64, 256, 256, 1);
    auto a = Config::tile_atom_to_shape_SFA(problem);
    auto b = Config::tile_atom_to_shape_SFB(problem);
    assert(a(0, 0, 0) != a(1, 0, 0));
    assert(b(0, 0, 0) == b(127, 0, 0));
    assert(b(0, 0, 0) != b(128, 0, 0));
    assert(a(0, 127, 0) != a(0, 128, 0));
    assert(b(0, 127, 0) != b(0, 128, 0));
}
