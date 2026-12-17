/* demo-meta
{
  "id": "cutlass.gemm.sm120_trivial_blockwise_scale_config",
  "learned": false,
  "title": "sm120_trivial_blockwise_scale_config · 用 SM120 乘加形状生成块尺度配置",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "sm120_trivial_blockwise_scale_config": "从静态 tile 的 M、N、K 三轴推导尺度分组大小"
  },
  "knowledge_points": [
    "用 64×128×64 的 tile 推导配置。A 的 M 粒度为 64，B 的 N 粒度为 128，两者的 K 粒度为 64。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.sm120_blockwise_scale_config"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/detail/blockwise_scale_layout.hpp>

int main() {
    using Tile = cute::Shape<cute::_64, cute::_128, cute::_64>;
    auto config = cutlass::detail::sm120_trivial_blockwise_scale_config(Tile{});
    static_assert(std::is_same_v<decltype(config), cutlass::detail::Sm120BlockwiseScaleConfig<64, 128, 64>>);
}
