/* demo-meta
{
  "id": "cutlass.gemm.sm1xx_block_scaled_tile_sfa",
  "learned": false,
  "title": "Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA · 生成 A 的尺度坐标布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA": "生成 A 的尺度坐标布局"
  },
  "knowledge_points": [
    "用不对称的 M/N 和两个批次核对偏移。A 的外轴取 M，K 每 16 个值共享一个尺度，批次间距为 3072 个尺度。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm1xx_block_scaled_config",
    "cute.layout.make_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>

using Sm1xxBlockScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<16>;

int main() {
    auto problem = cute::make_shape(129, 257, 144, 2);
    auto layout = Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA(problem);
    assert(layout(0, 15, 0) == 0);
    assert(layout(0, 16, 0) == 1);
    assert(layout(32, 16, 0) == 5);
    assert(layout(128, 0, 0) == 1536);
    assert(layout(0, 128, 0) == 1024);
    assert(layout(0, 0, 1) == 3072);
}
