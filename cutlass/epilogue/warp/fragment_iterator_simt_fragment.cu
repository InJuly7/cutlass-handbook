/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_simt_fragment",
  "learned": false,
  "title": "FragmentIteratorSimt::Fragment · 取得一次 SIMT 尾处理读取的片段类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorSimt::Fragment": "取得一次 SIMT 尾处理读取的片段类型。"
  },
  "knowledge_points": [
    "在 16×32 的 SIMT warp tile 中，单次读取返回 4 个 FP32 元素，每 lane 的完整累加器有 16 个元素。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.fragment_iterator_simt",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/epilogue/warp/fragment_iterator_simt.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cutlass::gemm::GemmShape<16, 32, 8>;
    using Policy = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>,
        cutlass::gemm::GemmShape<4, 4, 1>>;
    using Mma = cutlass::gemm::warp::MmaSimt<Tile, float, Row, float, Col, float, Row, Policy>;
    using FragmentIteratorSimt = cutlass::epilogue::warp::FragmentIteratorSimt<
        Tile, Mma::ThreadMma, Row, Policy>;
    static_assert(std::is_same_v<FragmentIteratorSimt::Fragment, cutlass::Array<float, 4>>);
    static_assert(FragmentIteratorSimt::AccumulatorTile::kElements == 16);
}
