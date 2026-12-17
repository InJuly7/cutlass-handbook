/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_tensor_op_add_tile_offset",
  "learned": false,
  "title": "TileIteratorTensorOp::add_tile_offset · 按行列 tile 移动累加片段",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorTensorOp::add_tile_offset": "按行列 tile 移动累加片段"
  },
  "knowledge_points": [
    "一个 warp 在行距为 24 的共享内存中移动到第 8 行第 8 列，写入 8×8 tile，再倒退一步读回原点。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.tile_iterator_tensor_op",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/epilogue/warp/tile_iterator_tensor_op.h>

using Tile = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Iterator = cutlass::epilogue::warp::TileIteratorTensorOp<Tile, Tile, float, Row>;

__global__ void check() {
    alignas(16) __shared__ float buffer[16 * 24];
    int lane = threadIdx.x;
    for (int i = lane; i < 16 * 24; i += 32) buffer[i] = -1.f;
    __syncwarp();

    Iterator cursor({buffer, Row(24)}, lane);
    cursor.TileIteratorTensorOp::add_tile_offset({1, 1});
    Iterator::Fragment values{float(2 * lane), float(2 * lane + 1)};
    cursor.store(values);
    __syncwarp();
    cursor.TileIteratorTensorOp::add_tile_offset({-1, -1});
    cursor.load(values);
    assert(values[0] == -1.f && values[1] == -1.f);
    for (int i = lane; i < 16 * 24; i += 32) {
        int row = i / 24;
        int col = i % 24;
        bool moved = row >= 8 && col >= 8 && col < 16;
        assert(buffer[i] == (moved ? float((row - 8) * 8 + col - 8) : -1.f));
    }
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
