/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator",
  "learned": false,
  "title": "MmaTensorOpMultiplicandTileIterator · 从乘数角色和指令 tile 确定 warp 的输入迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpMultiplicandTileIterator": "从乘数角色和指令 tile 确定 warp 的输入迭代器"
  },
  "knowledge_points": [
    "显式构造 A 的迭代器类型并与 FP16 warp MMA 的 IteratorA 对照，同时核对参与线程数和片段长度。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_tensor_op",
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.operand",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cutlass::gemm::GemmShape<32, 32, 16>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Half = cutlass::half_t;
    using WarpOp = cutlass::gemm::warp::DefaultMmaTensorOp<Tile, Instruction, Half, Row, Half, Col, float, Row>::Type;
    using Input = cutlass::gemm::warp::MmaTensorOpMultiplicandTileIterator<
        cutlass::MatrixShape<32, 16>, cutlass::gemm::Operand::kA, Half, Row,
        cutlass::MatrixShape<16, 16>, WarpOp::Policy::OpDelta::kRow, 32, 1>;
    static_assert(std::is_same_v<Input, WarpOp::IteratorA> && Input::kThreads == 32);
    static_assert(Input::Fragment::kElements == 16);
}
