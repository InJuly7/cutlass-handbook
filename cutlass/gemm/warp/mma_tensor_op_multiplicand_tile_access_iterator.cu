/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_access_iterator",
  "learned": false,
  "title": "MmaTensorOpMultiplicandTileAccessIterator · 按 warp 线程分工装入 A 的访问片段",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpMultiplicandTileAccessIterator": "按 warp 线程分工装入 A 的访问片段"
  },
  "knowledge_points": [
    "一个 warp 加载行主序 16×16 FP16 tile，对照每个 lane 的 8 个元素坐标。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.operand",
    "cutlass.numeric.half_t",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator.h>
#include <cutlass/gemm/warp/mma_tensor_op_tile_access_iterator.h>
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Tile = cutlass::MatrixShape<16, 16>;
using Cursor = cutlass::gemm::warp::MmaTensorOpMultiplicandTileAccessIterator<
    Tile, cutlass::gemm::Operand::kA, Half, Row, Tile, 1>;

__global__ void check() {
    alignas(16) __shared__ Half a[256];
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) a[i] = Half(float(i));
    __syncwarp();

    Cursor cursor({a, Row(16)}, lane);
    alignas(4) Cursor::Fragment tile{};
    cursor.load(tile);
    for (int i = 0; i < 8; ++i) {
        int row = lane / 4 + ((i / 2) % 2) * 8;
        int col = (lane % 4) * 2 + (i / 4) * 8 + i % 2;
        assert(int(float(tile[i])) == row * 16 + col);
    }
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
