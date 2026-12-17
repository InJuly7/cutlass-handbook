/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_fragment",
  "learned": false,
  "title": "MmaSimtTileIterator::Fragment · 取得 SIMT warp 的累加片段类型",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::Fragment": "取得 SIMT warp 的累加片段类型。"
  },
  "knowledge_points": [
    "在同一 4×8 lane 布局下比较两种 warp tile。16×32 和 32×32 的 tile 每 lane 分别保存 16 和 32 个 FP32 累加元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_tile_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>

template<int Rows, int Elements>
constexpr void check_fragment() {
    using Row = cutlass::layout::RowMajor;
    using Policy = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>,
        cutlass::gemm::GemmShape<4, 4, 1>>;
    using MmaSimtTileIterator = cutlass::gemm::warp::MmaSimtTileIterator<
        cutlass::MatrixShape<Rows, 32>, cutlass::gemm::Operand::kC, float, Row, Policy>;
    static_assert(std::is_same_v<typename MmaSimtTileIterator::Fragment, cutlass::Array<float, Elements>>);
}

int main() {
    check_fragment<16, 16>();
    check_fragment<32, 32>();
}
