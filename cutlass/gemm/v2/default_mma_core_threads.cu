/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_threads",
  "learned": false,
  "title": "DefaultMmaCore::kThreads · 读取经典 GEMM 主循环的线程数",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::kThreads": "读取经典 GEMM 主循环的线程数"
  },
  "knowledge_points": [
    "将线程块 tile 分为 2×2×2 个 warp tile，核对 SM75 的双缓冲和 SM80 的多级流水线均有 256 个参与线程。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/threadblock/default_mma_core_sm75.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using TuringInstruction = cutlass::gemm::GemmShape<16, 8, 8>;
using AmpereInstruction = cutlass::gemm::GemmShape<16, 8, 16>;

template<class Instruction, int stages>
using Core = cutlass::gemm::threadblock::DefaultMmaCore<
    Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
    cutlass::arch::OpClassTensorOp, stages>;

int main() {
    using DefaultMmaCore = Core<TuringInstruction, 2>;
    using Ampere = Core<AmpereInstruction, 3>;
    static_assert(DefaultMmaCore::kThreads == 256);
    static_assert(Ampere::kThreads == 256);
}
