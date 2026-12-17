/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator_fragment",
  "learned": false,
  "title": "MmaTensorOpMultiplicandTileIterator::Fragment · 取得 TensorOp 输入迭代器的片段类型",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpMultiplicandTileIterator::Fragment": "取得 TensorOp 输入迭代器的片段类型。"
  },
  "knowledge_points": [
    "对同一 FP16 warp MMA 核对 A、B 迭代器的片段类型，每 lane 的两个片段均有 16 个半精度元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>

template<class MmaTensorOpMultiplicandTileIterator>
constexpr void check_fragment() {
    using Fragment = typename MmaTensorOpMultiplicandTileIterator::Fragment;
    static_assert(std::is_same_v<Fragment, cutlass::Array<cutlass::half_t, 16>>);
}

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cutlass::gemm::GemmShape<32, 32, 16>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Half = cutlass::half_t;
    using Mma = cutlass::gemm::warp::DefaultMmaTensorOp<
        Tile, Instruction, Half, Row, Half, Col, float, Row>::Type;
    check_fragment<Mma::IteratorA>();
    check_fragment<Mma::IteratorB>();
}
