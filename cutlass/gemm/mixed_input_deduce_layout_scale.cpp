/* demo-meta
{
  "id": "cutlass.gemm.mixed_input_deduce_layout_scale",
  "learned": false,
  "title": "Sm100MixedInputBlockwiseScaleConfig::deduce_layout_scale · 推导混合输入的尺度布局类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100MixedInputBlockwiseScaleConfig::deduce_layout_scale": "返回单路缩放配置的布局类型，其中两个静态子轴控制分组大小"
  },
  "knowledge_points": [
    "外轴分组为 32，K 轴分组为 64，两个分组内部的步长为 0。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_mixed_input_blockwise_scale_config",
    "cute.layout.size",
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/sm100_mixed_dtype_blockwise_layout.hpp>

int main() {
    using Sm100MixedInputBlockwiseScaleConfig = cutlass::detail::Sm100MixedInputBlockwiseScaleConfig<32, 64>;
    auto layout = Sm100MixedInputBlockwiseScaleConfig::deduce_layout_scale();
    static_assert(cute::size<0, 0>(layout) == 32 && cute::size<1, 0>(layout) == 64);
    static_assert(cute::stride<0, 0>(layout) == 0 && cute::stride<1, 0>(layout) == 0);
}
