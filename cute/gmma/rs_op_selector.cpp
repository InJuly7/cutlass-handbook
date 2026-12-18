/* demo-meta
{
  "id": "cute.gmma.rs_op_selector",
  "learned": false,
  "title": "rs_op_selector - 选择寄存器 A 与共享内存 B 的 GMMA",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "rs_op_selector": "选择寄存器 A 与共享内存 B 的 GMMA"
  },
  "knowledge_points": [
    "对 FP16 输入和 FP32 累加, 编译期核对 N=64 与 N=128 时的操作类型."
  ],
  "prerequisites": [
    "cute.gmma.rs_tf32",
    "cute.gmma.ss_op_selector",
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.tensor.make_identity_tensor",
    "cute.atom.partition_fragment_a",
    "cute.arch.layout_mn_inter_atom"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    using Small = Shape<_64, _64, _16>;
    using Wide = Shape<_64, _128, _16>;
    using A = decltype(GMMA::rs_op_selector<H, H, float, Small>());
    using B = decltype(GMMA::rs_op_selector<H, H, float, Wide>());
    constexpr auto k = GMMA::Major::K;
    static_assert(std::is_same_v<A, GMMA::MMA_64x64x16_F32F16F16_RS<k,k>>);
    static_assert(std::is_same_v<B, GMMA::MMA_64x128x16_F32F16F16_RS<k,k>>);
}
