/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_blockwise_scale_config",
  "learned": false,
  "title": "Sm100MixedInputBlockwiseScaleConfig · 配置混合输入的单路缩放",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100MixedInputBlockwiseScaleConfig": "对需要缩放的一路输入设定 M 或 N 方向的粒度及 K 粒度"
  },
  "knowledge_points": [
    "输入的外轴按 32 元素分组，K 按 64 元素分组。布局的第三轴表示批次。"
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/sm100_mixed_dtype_blockwise_layout.hpp>

int main() {
    using Scale = cutlass::detail::Sm100MixedInputBlockwiseScaleConfig<32, 64>;
    auto layout = Scale::tile_atom_to_shape_scale(cute::make_shape(64, 128, 2));
    assert(layout(31, 63, 0) == 0);
    assert(layout(32, 0, 0) == 1 && layout(0, 64, 0) == 2);
    assert(layout(0, 0, 1) == 4);
}
