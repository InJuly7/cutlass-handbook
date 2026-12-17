/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_tensor_op_multiplicand_tile_iterator_add_tile_offset",
  "learned": false,
  "title": "MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset · 移动 Volta 乘数的交错 tile",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset": "移动 Volta 乘数的交错 tile"
  },
  "knowledge_points": [
    "一个 warp 在 2×2 个 32×32 tile 间向右移动一个指令列组，再向下移动 32 行，再使用负偏移返回原点。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_volta_tensor_op_multiplicand_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h>

using Half = cutlass::half_t;
using Layout = cutlass::layout::RowMajorVoltaTensorOpMultiplicandCrosswise<16, 32>;
using Cursor = cutlass::gemm::warp::MmaVoltaTensorOpMultiplicandTileIterator<
    cutlass::MatrixShape<32, 32>, cutlass::gemm::Operand::kA, Half, Layout,
    cutlass::MatrixShape<16, 4>, 1, 32>;

__global__ void check() {
    alignas(16) __shared__ Half buffer[64 * 64];
    int lane = threadIdx.x;
    auto layout = Layout::packed({64, 64});
    for (int i = lane; i < 64 * 64; i += 32) {
        int row = i / 64;
        int col = i % 64;
        buffer[layout({row, col})] = Half(float(10 * (row / 32) + col / 4));
    }
    __syncwarp();

    Cursor cursor({buffer, layout}, lane);
    Cursor::Fragment fragment{};
    cursor.MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset({0, 1});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(int(float(fragment[i])) == 1);
    cursor.MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset({1, 0});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(int(float(fragment[i])) == 11);
    cursor.MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset({-1, -1});
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) assert(int(float(fragment[i])) == 0);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
