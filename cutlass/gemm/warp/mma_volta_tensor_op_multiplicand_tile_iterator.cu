/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_volta_tensor_op_multiplicand_tile_iterator",
  "learned": false,
  "title": "MmaVoltaTensorOpMultiplicandTileIterator · 从 Volta 布局装入 warp 乘数片段",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaVoltaTensorOpMultiplicandTileIterator": "从 Volta 布局装入 warp 乘数片段"
  },
  "knowledge_points": [
    "将 32×32 的 A tile 按 Volta 地址写入共享内存，对每个 lane 验证读取的列标记。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major_volta_tensor_op_multiplicand_crosswise",
    "cutlass.layout.matrix_shape",
    "cutlass.numeric.half_t",
    "cutlass.gemm.operand"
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
    alignas(16) __shared__ Half buffer[32 * 32];
    int lane = threadIdx.x;
    auto layout = Layout::packed({32, 32});
    for (int i = lane; i < 32 * 32; i += 32) {
        int row = i / 32;
        int col = i % 32;
        buffer[layout({row, col})] = Half(float(col + 1));
    }
    __syncwarp();

    Cursor cursor({buffer, layout}, lane);
    Cursor::Fragment fragment{};
    cursor.load(fragment);
    for (int i = 0; i < Cursor::Fragment::kElements; ++i) {
        assert(int(float(fragment[i])) == i % 4 + 1);
    }
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
