/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_elements_per_access",
  "learned": false,
  "title": "Epilogue::kElementsPerAccess · 读取默认尾处理的向量宽度",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Epilogue::kElementsPerAccess": "读取默认尾处理的向量宽度"
  },
  "knowledge_points": [
    "用 SM80 默认 TensorOp 尾处理核对 Epilogue 与 OutputTileIterator 公开的向量宽度均为 4。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.epilogue_base_warp_count",
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator_elements_per_access"
  ],
  "cuda_arch": "sm_90a"
}
*/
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
    using Epilogue = Chosen::GemmKernel::Epilogue;
    static_assert(Epilogue::kElementsPerAccess == Epilogue::OutputTileIterator::kElementsPerAccess);
    static_assert(Epilogue::kElementsPerAccess == 4);
}
