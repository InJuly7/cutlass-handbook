/* demo-meta
{
  "id": "cutlass.gemm.sm103_block_scaled_config",
  "learned": false,
  "title": "Sm103BlockScaledConfig · 读取 SM103 Ultra 的尺度存储块",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm103BlockScaledConfig": "读取 SM103 Ultra 的尺度存储块"
  },
  "knowledge_points": [
    "每组仍共享 16 个 K 元素。SM103 将 128 个 M/N 位置拆为 8×4×4，核对第 8 和第 32 个位置的尺度偏移。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm1xx_block_scaled_config",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm103_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>

using Sm103BlockScaledConfig = cutlass::detail::Sm103BlockScaledConfig<16>;

int main() {
    using Atom = Sm103BlockScaledConfig::SfAtom;
    static_assert(Sm103BlockScaledConfig::SFVecSize == 16);
    assert(Atom{}(8, 0) == 128);
    assert(Atom{}(32, 0) == 4);
    using Sm1xxBlockScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<16>;
    using Original = Sm1xxBlockScaledConfig::SfAtom;
    static_assert(!std::is_same_v<decltype(Atom{}.shape()), decltype(Original{}.shape())>);
    assert(Original{}(8, 0) == 128);
    assert(Atom{}(1, 0) == Original{}(1, 0));
    assert(Atom{}(31, 0) == 496);
}
