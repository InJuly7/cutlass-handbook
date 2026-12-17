/* demo-meta
{
  "id": "cutlass.epilogue.warp.fragment_iterator_simt",
  "learned": false,
  "title": "FragmentIteratorSimt · 按 epilogue 访问顺序从 SIMT 累加器读出切片",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FragmentIteratorSimt": "按 epilogue 访问顺序从 SIMT 累加器读出切片"
  },
  "knowledge_points": [
    "以唯一值初始化一个 lane 的完整累加器，逐次比较切片，并核对所有元素都被覆盖。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.warp.mma_simt",
    "cutlass.gemm.warp.mma_simt_policy",
    "cutlass.layout.rowmajorinterleaved"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/epilogue/warp/fragment_iterator_simt.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16, 32, 8>;
using Policy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
using WarpOp = cutlass::gemm::warp::MmaSimt<Tile, float, Row, float, Col, float, Row, Policy>;

int main() {
    using Iterator = cutlass::epilogue::warp::FragmentIteratorSimt<
        Tile, WarpOp::ThreadMma, Row, Policy>;
    Iterator::AccumulatorTile accumulator{};
    for (int i = 0; i < 16; ++i) accumulator[i] = float(i + 11);
    Iterator iterator(accumulator);
    using Fragment = Iterator::Fragment;
    static_assert(Fragment::kElements * Iterator::kIterations == 16);
    for (int step = 0; step < Iterator::kIterations; ++step) {
        Fragment fragment{};
        iterator.load(fragment);
        for (int i = 0; i < Fragment::kElements; ++i)
            assert(fragment[i] == accumulator[step * Fragment::kElements + i]);
        ++iterator;
    }
}
