/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma",
  "learned": false,
  "title": "DefaultMma · 从架构、元素和访问对齐配置生成主循环",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMma": "从架构、元素和访问对齐配置生成主循环"
  },
  "knowledge_points": [
    "构造 SM80 的 FP16 双输入主循环，核对 A 的访问向量以及流水线级数。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core",
    "cutlass.transform.predicated_tile_access_iterator",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80"
  ],
  "cuda_arch": "sm_90a"
}
*/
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
    using Mainloop = Config::ThreadblockMma;
    static_assert(Mainloop::Base::kStages == 3);
    static_assert(Config::IteratorA::AccessType::kElements == 8);
}
