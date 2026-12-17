/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_simt_canonical",
  "learned": false,
  "title": "TileIteratorSimtCanonical · 把 SIMT 累加片段逐组写回标准矩阵",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorSimtCanonical": "把 SIMT 累加片段逐组写回标准矩阵"
  },
  "knowledge_points": [
    "一个 warp 从四个相邻行位置依次写入片段，对 16×32 行主序输出逐元素核对。"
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
#include <cutlass/epilogue/warp/tile_iterator_simt.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16, 32, 8>;
using Policy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
using WarpOp = cutlass::gemm::warp::MmaSimt<Tile, float, Row, float, Col, float, Row, Policy>;
using Iterator = cutlass::epilogue::warp::TileIteratorSimtCanonical<Tile, WarpOp::ThreadMma, float, Row, Policy>;

__global__ void scatter(float* output) {
    int lane = threadIdx.x;
    int lane_row = 2 * (lane / 16) + lane % 2;
    int lane_col = (lane % 16) / 2;
    Iterator iterator({output, Row(32)}, lane);
    for (int step = 0; step < 4; ++step) {
        Iterator::Fragment fragment{};
        for (int i = 0; i < 4; ++i) fragment[i] = float((lane_row * 4 + step) * 32 + lane_col * 4 + i);
        iterator.store(fragment);
        ++iterator;
    }
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 512 * sizeof(float));
    assert(status == cudaSuccess);
    scatter<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 512; ++i) assert(output[i] == float(i));
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
