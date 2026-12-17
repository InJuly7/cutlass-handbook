/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_accumulator_tile_iterator",
  "learned": false,
  "title": "MmaTensorOpAccumulatorTileIterator · 按 warp 累加器的 lane 归属写回矩阵",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpAccumulatorTileIterator": "按 warp 累加器的 lane 归属写回矩阵"
  },
  "knowledge_points": [
    "用 16×8 指令 tile 验证每 lane 负责上下两个各含两个元素的区块，对输出逐元素核对。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator.h>

using Row = cutlass::layout::RowMajor;
using Iterator = cutlass::gemm::warp::MmaTensorOpAccumulatorTileIterator<
    cutlass::MatrixShape<16, 8>, float, Row, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::MatrixShape<1, 1>>;

__global__ void scatter(float* output) {
    int lane = threadIdx.x;
    Iterator iterator({output, Row(8)}, lane);
    Iterator::Fragment fragment{};
    for (int i = 0; i < 4; ++i) fragment[i] = float(lane * 10 + i);
    iterator.store(fragment);
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 128 * sizeof(float));
    assert(status == cudaSuccess);
    scatter<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int row = 0; row < 16; ++row) {
        for (int col = 0; col < 8; ++col) {
            int lane = (row % 8) * 4 + col / 2;
            assert(output[row * 8 + col] == float(lane * 10 + row / 8 * 2 + col % 2));
        }
    }
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
