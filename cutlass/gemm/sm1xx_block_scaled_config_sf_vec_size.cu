/* demo-meta
{
  "id": "cutlass.gemm.sm1xx_block_scaled_config_sf_vec_size",
  "learned": false,
  "title": "Sm1xxBlockScaledConfig::SFVecSize · 读取布局配置的尺度粒度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm1xxBlockScaledConfig::SFVecSize": "取得布局配置中一个尺度因子覆盖的 K 轴元素数。"
  },
  "knowledge_points": [
    "对相同的 K=192 计算每行的逻辑尺度数。16 元素一组需要 12 个尺度，32 元素一组需要 6 个尺度。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm1xx_block_scaled_config"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/detail/sm100_blockscaled_layout.hpp>

template<int Width>
constexpr int scales_per_row(int reduction_extent) {
    using Sm1xxBlockScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<Width>;
    return reduction_extent / Sm1xxBlockScaledConfig::SFVecSize;
}

int main() {
    constexpr int reduction_extent = 192;
    static_assert(scales_per_row<16>(reduction_extent) == 12);
    static_assert(scales_per_row<32>(reduction_extent) == 6);
}
