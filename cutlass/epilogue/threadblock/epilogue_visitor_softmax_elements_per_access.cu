/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_visitor_softmax_elements_per_access",
  "learned": false,
  "title": "EpilogueVisitorSoftmax::kElementsPerAccess · 读取 Softmax visitor 的输出向量长度",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EpilogueVisitorSoftmax::kElementsPerAccess": "读取 Softmax visitor 的输出向量长度"
  },
  "knowledge_points": [
    "Softmax visitor 从原尾处理输出迭代器读取向量宽度，核对两者均为 4 个 FP32 元素。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.epilogue_visitor_softmax",
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator_elements_per_access"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/arch/memory.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
using End = cutlass::epilogue::thread::LinearCombination<
    float, 4, float, float, cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Kernel = cutlass::gemm::kernel::DefaultGemm<Half, Row, 8, Half, Col, 8, float, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, Tile, Inst, End, Grid, 3, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;
using Old = Kernel::Epilogue;
using EpilogueVisitorSoftmax = cutlass::epilogue::threadblock::EpilogueVisitorSoftmax<
    Tile, Kernel::kThreadCount, Old::OutputTileIterator, float, float, float, float, End>;

int main() {
    static_assert(EpilogueVisitorSoftmax::kElementsPerAccess == Old::OutputTileIterator::kElementsPerAccess);
    static_assert(EpilogueVisitorSoftmax::kElementsPerAccess == 4);
}
