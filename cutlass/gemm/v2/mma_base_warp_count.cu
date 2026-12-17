/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_base_warp_count",
  "learned": false,
  "title": "MmaBase::WarpCount · 读取主循环继承的 warp 分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaBase::WarpCount": "读取主循环继承的 warp 分块"
  },
  "knowledge_points": [
    "从三级主循环的基类取出 WarpCount，核对 4 个 M 分片、1 个 N 分片和 2 个 K 分片。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.mma_multistage"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<32, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

int main() {
    using Config = cutlass::gemm::threadblock::DefaultMma<
        Half, Row, 8, Half, Col, 8, float, Row, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, Block, Warp, Instruction, 3, cutlass::arch::OpMultiplyAdd>;
    using Mainloop = Config::ThreadblockMma;
    using MmaBase = Mainloop::Base;
    using Count = MmaBase::WarpCount;
    static_assert(Count::kM == 4 && Count::kN == 1 && Count::kK == 2);
    static_assert(std::is_same_v<Count, cutlass::gemm::GemmShape<4, 1, 2>>);
}
