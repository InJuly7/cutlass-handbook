/* demo-meta
{
  "id": "cutlass.gemm.sm103_block_scaled_tile_sfa",
  "learned": false,
  "title": "Sm103BlockScaledConfig::tile_atom_to_shape_SFA · 为 SM103 Ultra 生成 A 的尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm103BlockScaledConfig::tile_atom_to_shape_SFA": "为 SM103 Ultra 生成 A 的尺度布局"
  },
  "knowledge_points": [
    "用不同的 M、N 和两个批次核对 A 的尺度布局。每 16 个 K 输入共享同一个尺度，批次间距为 3072 个尺度。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm103_block_scaled_config",
    "cute.layout.make_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm103_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>

using Sm103BlockScaledConfig = cutlass::detail::Sm103BlockScaledConfig<16>;

int main() {
    auto problem = cute::make_shape(129, 257, 144, 2);
    auto scale = Sm103BlockScaledConfig::tile_atom_to_shape_SFA(problem);
    assert(scale(0, 15, 0) == 0);
    assert(scale(0, 16, 0) == 1);
    assert(scale(32, 16, 0) == 5);
    assert(scale(0, 0, 1) == 3072);
}
