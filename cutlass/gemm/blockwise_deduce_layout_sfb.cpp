/* demo-meta
{
  "id": "cutlass.gemm.blockwise_deduce_layout_sfb",
  "learned": false,
  "title": "Sm90BlockwiseScaleConfig::deduce_layoutSFB · 推导B尺度的布局类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm90BlockwiseScaleConfig::deduce_layoutSFB": "从块尺度配置推出模板可用的布局类型，保留静态分组大小"
  },
  "knowledge_points": [
    "静态分组大小分别是 64 和 128。分组内部的两个坐标步长都为 0。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm90_blockwise_scale_config",
    "cute.layout.size",
    "cute.layout.stride",
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/blockwise_scale_layout.hpp>

int main() {
    using Sm90BlockwiseScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<32, 64, 128>;
    auto layout = Sm90BlockwiseScaleConfig::deduce_layoutSFB();
    static_assert(cute::size<0, 0>(layout) == 64 && cute::size<1, 0>(layout) == 128);
    static_assert(cute::stride<0, 0>(layout) == 0 && cute::stride<1, 0>(layout) == 0);
}
