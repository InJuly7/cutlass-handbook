/* demo-meta
{
  "id": "cutlass.gemm.mixed_input_tile_atom_to_shape_scale",
  "learned": false,
  "title": "Sm100MixedInputBlockwiseScaleConfig::tile_atom_to_shape_scale · 生成混合输入的尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100MixedInputBlockwiseScaleConfig::tile_atom_to_shape_scale": "按给定输入的外轴、K 轴和批次大小实例化单路缩放布局"
  },
  "knowledge_points": [
    "外轴 65 和 K 轴 129 要分别向上取整为三组。第二个批次从第 9 个尺度起存放。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_mixed_input_blockwise_scale_config"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/sm100_mixed_dtype_blockwise_layout.hpp>

int main() {
    using Sm100MixedInputBlockwiseScaleConfig = cutlass::detail::Sm100MixedInputBlockwiseScaleConfig<32, 64>;
    auto layout = Sm100MixedInputBlockwiseScaleConfig::tile_atom_to_shape_scale(cute::make_shape(65, 129, 2));
    assert(layout(64, 0, 0) == 2 && layout(0, 128, 0) == 6);
    assert(layout(64, 128, 0) == 8 && layout(0, 0, 1) == 9);
}
