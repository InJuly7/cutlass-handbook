/* demo-meta
{
  "id": "cute.arch.mma_traits_sf_vec_size",
  "learned": false,
  "title": "MMA_Traits::SFVecSize · 读取块缩放乘加的尺度粒度",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::SFVecSize": "读取乘加指令在 K 轴上由一个尺度因子覆盖的输入元素数。"
  },
  "knowledge_points": [
    "核对 SM120 NVFP4 的 16 和 MXFP4 的 32。分别读 traits 的成员和乘加计划继承的同一成员。"
  ],
  "prerequisites": [
    "cute.arch.sm120_16x8x64_tn_vs",
    "cute.atom.mma_traits",
    "cute.atom.mma_atom",
    "cute.atom.make_tiled_mma"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <cute/tensor.hpp>

namespace BlockScaled = cute::SM120::BLOCKSCALED;
using Element = cutlass::float_e2m1_t;
using NvOp = BlockScaled::SM120_16x8x64_TN_VS<Element, Element, float, cutlass::float_ue4m3_t, 16>;
using MxOp = BlockScaled::SM120_16x8x64_TN_VS<Element, Element, float, cutlass::float_ue8m0_t, 32>;

template<class Operation, int Width>
constexpr void check_scale_width() {
    using MMA_Traits = cute::MMA_Traits<Operation>;
    using Plan = decltype(cute::make_tiled_mma(cute::MMA_Atom<Operation>{}));
    static_assert(MMA_Traits::SFVecSize == Width);
    static_assert(Plan::SFVecSize == MMA_Traits::SFVecSize);
}

int main() {
    check_scale_width<NvOp, 16>();
    check_scale_width<MxOp, 32>();
}
