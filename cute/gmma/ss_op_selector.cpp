/* demo-meta
{
  "id": "cute.gmma.ss_op_selector",
  "learned": false,
  "title": "ss_op_selector - 根据静态块形状选择指令",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ss_op_selector": "从输入类型, 累加类型和目标形状推导共享内存到共享内存输入的 GMMA 操作类型."
  },
  "knowledge_points": [
    "固定 M=64 和 K=16, 将 N 从 64 改为 192. 编译期核对两次选择得到的指令类型."
  ],
  "prerequisites": [
    "cute.arch.gmma_n8",
    "cute.layout.shape",
    "cutlass.numeric.half_t",
    "cute.gmma.major",
    "cute.atom.c_registers",
    "cutlass.pipeline.warpgroup_size"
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
    using Wide = Shape<_64, Int<192>, _16>;
    using A = decltype(GMMA::ss_op_selector<H, H, float, Small>());
    using B = decltype(GMMA::ss_op_selector<H, H, float, Wide>());
    constexpr auto k = GMMA::Major::K;
    static_assert(std::is_same_v<A, SM90_64x64x16_F32F16F16_SS<k,k>>);
    static_assert(std::is_same_v<B, SM90_64x192x16_F32F16F16_SS<k,k>>);
}
