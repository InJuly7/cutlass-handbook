/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_warp_count",
  "learned": false,
  "title": "DefaultMmaCore::WarpCount · 读取经典 GEMM 配置的 MNK warp 数",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::WarpCount": "读取经典 GEMM 配置的 MNK warp 数"
  },
  "knowledge_points": [
    "用 128×64×64 CTA tile 和 32×64×32 warp tile 核对 (4,1,2) 及总线程数。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core",
    "cutlass.gemm.v2.default_mma_core_threads"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<32, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

int main() {
    using DefaultMmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
        Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
        cutlass::arch::OpClassTensorOp, 3>;
    using Count = DefaultMmaCore::WarpCount;
    static_assert(Count::kM == 4 && Count::kN == 1 && Count::kK == 2);
    static_assert(Count::kCount == 8 && DefaultMmaCore::kThreads == 256);
}
