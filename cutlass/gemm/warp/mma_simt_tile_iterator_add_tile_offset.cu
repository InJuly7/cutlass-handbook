/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator_add_tile_offset",
  "learned": false,
  "title": "MmaSimtTileIterator::add_tile_offset · 以逻辑 tile 坐标移动 SIMT 乘数",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator::add_tile_offset": "以逻辑 tile 坐标移动 SIMT 乘数"
  },
  "knowledge_points": [
    "一个 warp 按行列 tile 移动 B 乘数，比较移动后由各 lane 取得的片段并验证复位。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_tile_iterator",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_simt.h>

using Row = cutlass::layout::RowMajor;
using Policy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
using Cursor = cutlass::gemm::warp::MmaSimtTileIterator<
    cutlass::MatrixShape<8, 32>, cutlass::gemm::Operand::kB, float, Row, Policy>;

__global__ void check() {
    __shared__ float buffer[16 * 64];
    int lane = threadIdx.x;
    for (int i = lane; i < 16 * 64; i += 32) {
        int row = i / 64;
        int col = i % 64;
        buffer[i] = float(10 * (row / 8) + col / 32);
    }
    __syncwarp();

    Cursor cursor({buffer, Row(64)}, lane);
    Cursor::Fragment fragment{};
    cursor.MmaSimtTileIterator::add_tile_offset({1, 0});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(fragment[i] == 10.f);
    cursor.MmaSimtTileIterator::add_tile_offset({0, 1});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(fragment[i] == 11.f);
    cursor.MmaSimtTileIterator::add_tile_offset({-1, -1});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(fragment[i] == 0.f);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
