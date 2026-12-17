/* demo-meta
{
  "id": "cutlass.gemm.sm1xx_block_scaled_tile_sfb",
  "learned": false,
  "title": "Sm1xxBlockScaledConfig::tile_atom_to_shape_SFB · 生成 B 的尺度坐标布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm1xxBlockScaledConfig::tile_atom_to_shape_SFB": "生成 B 的尺度坐标布局"
  },
  "knowledge_points": [
    "用不对称的 M/N 和两个批次核对偏移。B 的外轴取 N，K 每 16 个值共享一个尺度，批次间距为 4608 个尺度。"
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
    auto layout = Sm1xxBlockScaledConfig::tile_atom_to_shape_SFB(problem);
    assert(layout(0, 15, 0) == 0);
    assert(layout(0, 16, 0) == 1);
    assert(layout(32, 16, 0) == 5);
    assert(layout(256, 0, 0) == 3072);
    assert(layout(0, 128, 0) == 1024);
    assert(layout(0, 0, 1) == 4608);
}
