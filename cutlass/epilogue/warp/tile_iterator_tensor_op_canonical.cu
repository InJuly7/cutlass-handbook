/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_tensor_op_canonical",
  "learned": false,
  "title": "TileIteratorTensorOpCanonical · 用 warp 将 TensorOp 的行片段写回普通行主序矩阵",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorTensorOpCanonical": "用 warp 将 TensorOp 的行片段写回普通行主序矩阵"
  },
  "knowledge_points": [
    "逐 lane 写出两组各两个元素。比较前八行和后八行的精确归属及值。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/epilogue/warp/tile_iterator_tensor_op.h>

using Tile = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Iterator = cutlass::epilogue::warp::TileIteratorTensorOpCanonical<Tile, Tile, float, Row>;

__global__ void scatter(float* output) {
    int lane = threadIdx.x;
    Iterator iterator({output, Row(8)}, lane);
    Iterator::Fragment first{float(2 * lane), float(2 * lane + 1)};
    Iterator::Fragment second{float(64 + 2 * lane), float(65 + 2 * lane)};
    iterator.store(first);
    ++iterator;
    iterator.store(second);
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 128 * sizeof(float));
    assert(status == cudaSuccess);
    scatter<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) assert(output[i] == float(i));
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
