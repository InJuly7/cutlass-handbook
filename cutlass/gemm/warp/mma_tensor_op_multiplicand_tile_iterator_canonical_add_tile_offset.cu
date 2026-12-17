/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator_canonical_add_tile_offset",
  "learned": false,
  "title": "MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset · 移动 warp 的乘数 tile",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset": "移动 warp 的乘数 tile"
  },
  "knowledge_points": [
    "一个 warp 从 2×2 个 16×16 tile 中读取带不同标记的片段，验证列移动、行移动和逆向复位。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator_canonical",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator.h>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm80.h>
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Tile = cutlass::MatrixShape<16, 16>;
using Cursor = cutlass::gemm::warp::MmaTensorOpMultiplicandTileIteratorCanonical<
    Tile, cutlass::gemm::Operand::kA, Half, Row, Tile, 1>;

__global__ void check() {
    alignas(16) __shared__ Half a[32 * 32];
    int lane = threadIdx.x;
    for (int i = lane; i < 32 * 32; i += 32)
        a[i] = Half(float(10 * (i / 32 / 16) + i % 32 / 16));
    __syncwarp();

    Cursor cursor({a, Row(32)}, lane);
    alignas(4) Cursor::Fragment tile{};
    cursor.load(tile);
    for (int i = 0; i < 8; ++i) assert(int(float(tile[i])) == 0);
    cursor.MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset({0, 1});
    cursor.load(tile);
    for (int i = 0; i < 8; ++i) assert(int(float(tile[i])) == 1);
    cursor.MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset({1, 0});
    cursor.load(tile);
    for (int i = 0; i < 8; ++i) assert(int(float(tile[i])) == 11);
    cursor.MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset({-1, -1});
    cursor.load(tile);
    for (int i = 0; i < 8; ++i) assert(int(float(tile[i])) == 0);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
