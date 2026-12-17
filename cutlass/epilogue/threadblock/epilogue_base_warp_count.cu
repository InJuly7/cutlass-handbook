/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_base_warp_count",
  "learned": false,
  "title": "EpilogueBase::WarpCount · 读取尾处理的输出 warp 网格与 K 分片数",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EpilogueBase::WarpCount": "读取尾处理的输出 warp 网格与 K 分片数"
  },
  "knowledge_points": [
    "核对尾处理从输出分块推导 M/N 两轴，并将两个 K 部分累加分片计入总 warp 数。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/default_gemm.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<32, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

using Output = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using BlockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

int main() {
    using Chosen = cutlass::gemm::kernel::DefaultGemm<
        Half, Row, 8, Half, Col, 8, float, Row, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, Block, Warp, Instruction, Output, BlockSwizzle, 3, false,
        cutlass::arch::OpMultiplyAdd>;
    using EpilogueBase = Chosen::GemmKernel::Epilogue::Base;
    using Count = EpilogueBase::WarpCount;
    static_assert(std::is_same_v<Count, cutlass::gemm::GemmShape<4, 1, 2>>);
    static_assert(Count::kK == EpilogueBase::kPartitionsK);
}
