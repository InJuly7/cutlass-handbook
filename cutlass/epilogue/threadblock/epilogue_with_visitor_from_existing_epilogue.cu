/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_with_visitor_from_existing_epilogue",
  "learned": false,
  "title": "EpilogueWithVisitorFromExistingEpilogue · 把旧式 GEMM 的尾处理改接到 visitor",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EpilogueWithVisitorFromExistingEpilogue": "把旧式 GEMM 的尾处理改接到 visitor"
  },
  "knowledge_points": [
    "从现有 SM80 epilogue 继承累加器、共享内存迭代器及线程交换方式，并确认生成类型接受 Softmax visitor。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel",
    "cutlass.epilogue.threadblock.epilogue_visitor_softmax",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.scale_type",
    "cutlass.epilogue.threadblock.shared_load_iterator",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/arch/memory.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h>
#include <cutlass/epilogue/threadblock/epilogue_with_visitor.h>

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
using Visitor = cutlass::epilogue::threadblock::EpilogueVisitorSoftmax<
    Tile, Kernel::kThreadCount, Old::OutputTileIterator, float, float, float, float, End>;

int main() {
    using New = cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<Visitor, Old>::Epilogue;
    static_assert(std::is_same_v<New::Visitor, Visitor>);
    using SharedReader = typename Old::SharedLoadIterator;
    static_assert(std::is_same_v<New::SharedLoadIterator, SharedReader>);
    static_assert(std::is_same_v<New::WarpTileIterator, Old::WarpTileIterator>);
}
