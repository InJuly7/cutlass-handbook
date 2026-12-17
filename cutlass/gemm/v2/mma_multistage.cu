/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_multistage",
  "learned": false,
  "title": "MmaMultistage · 组装 SM80 的三级异步 CTA 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaMultistage": "组装 SM80 的三级异步 CTA 主循环"
  },
  "knowledge_points": [
    "显式把全局和共享迭代器、缓存策略与调度级数接到主循环，核对三阶段配置等于构建器选出的类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

using Config = cutlass::gemm::threadblock::DefaultMma<
    Half, Row, 8, Half, Col, 8, float, Row, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, Block, Warp, Instruction, 3, cutlass::arch::OpMultiplyAdd>;

int main() {
    using Core = Config::MmaCore;
    using Built = Config::ThreadblockMma;
    using Mainloop = cutlass::gemm::threadblock::MmaMultistage<
        Block, Config::IteratorA, Core::SmemIteratorA, Built::kCacheOpA,
        Config::IteratorB, Core::SmemIteratorB, Built::kCacheOpB,
        float, Row, Core::MmaPolicy, 3>;
    static_assert(std::is_same_v<Built, Mainloop>);
    static_assert(Mainloop::Base::kStages == 3);
}
