/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_tensor_op_fragment",
  "learned": false,
  "title": "FragmentIteratorTensorOp::Fragment · 取得一次 TensorOp 尾处理读取的片段类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorTensorOp::Fragment": "取得一次 TensorOp 尾处理读取的片段类型。"
  },
  "knowledge_points": [
    "采用 8×8×4 FP64 指令时，32×32 warp tile 的单次读取返回 8 个 double，每 lane 的完整累加器有 32 个 double。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.fragment_iterator_tensor_op",
    "cutlass.gemm.v2.default_mma_tensor_op"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
#include <cutlass/epilogue/warp/fragment_iterator_tensor_op.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Warp = cutlass::gemm::GemmShape<32, 32, 4>;
    using Instruction = cutlass::gemm::GemmShape<8, 8, 4>;
    using Mma = cutlass::gemm::warp::DefaultMmaTensorOp<
        Warp, Instruction, double, Row, double, Col, double, Row>::Type;
    using FragmentIteratorTensorOp = cutlass::epilogue::warp::FragmentIteratorTensorOp<
        Warp, Instruction, double, Mma::Policy::Operator::FragmentC, Row>;
    static_assert(std::is_same_v<FragmentIteratorTensorOp::Fragment, cutlass::Array<double, 8>>);
    static_assert(FragmentIteratorTensorOp::AccumulatorTile::kElements == 32);
}
