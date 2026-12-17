/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core",
  "learned": false,
  "title": "DefaultMmaCore · 由分块和操作数布局生成共享迭代器与 warp 策略",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore": "由分块和操作数布局生成共享迭代器与 warp 策略"
  },
  "knowledge_points": [
    "同一个 128×128×32 CTA tile 由四个 64×64×32 warp tile 组成，核对线程数和计算策略的 warp tile。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_tensor_op",
    "cutlass.gemm.tensor_op"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

int main() {
    using Core = cutlass::gemm::threadblock::DefaultMmaCore<
        Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
        cutlass::arch::OpClassTensorOp, 3>;
    static_assert(Core::kThreads == 128);
    static_assert(std::is_same_v<typename Core::MmaPolicy::Operator::Shape, Warp>);
    static_assert(Core::SmemIteratorA::AccessType::kElements > 0);
}
