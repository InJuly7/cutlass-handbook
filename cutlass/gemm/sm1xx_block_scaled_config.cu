/* demo-meta
{
  "id": "cutlass.gemm.sm1xx_block_scaled_config",
  "learned": false,
  "title": "Sm1xxBlockScaledConfig · 配置 NVFP4 的尺度布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm1xxBlockScaledConfig": "配置 NVFP4 的尺度布局"
  },
  "knowledge_points": [
    "用 16 个输入共享一个尺度，与 32 元素版本比较。两种配置都按每 128 个 M 或 N 位置、每四个 K 尺度组成基本存储块。"
  ],
  "prerequisites": [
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
    using Wider = cutlass::detail::Sm1xxBlockScaledConfig<32>;
    static_assert(Sm1xxBlockScaledConfig::SFVecSize == 16);
    static_assert(Wider::SFVecSize == 32);
    static_assert(int(Sm1xxBlockScaledConfig::Blk_MN{}) == 128);
    static_assert(int(Sm1xxBlockScaledConfig::Blk_SF{}) == 4);
}
