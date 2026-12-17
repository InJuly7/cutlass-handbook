/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_tile_iterator",
  "learned": false,
  "title": "MmaSimtTileIterator · 按 SIMT lane 布局读取每个线程的矩阵块",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtTileIterator": "按 SIMT lane 布局读取每个线程的矩阵块"
  },
  "knowledge_points": [
    "在 16×32 输入上逐项核对每 lane 的 4×4 累加块，列轴 lane 按两行交错。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.warp.mma_simt_policy",
    "cutlass.gemm.operand",
    "cutlass.layout.rowmajorinterleaved"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_simt.h>

using Row = cutlass::layout::RowMajor;
using Policy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
using Iterator = cutlass::gemm::warp::MmaSimtTileIterator<
    cutlass::MatrixShape<16, 32>, cutlass::gemm::Operand::kC, float, Row, Policy>;

__global__ void gather(float* source, float* output) {
    int lane = threadIdx.x;
    Iterator iterator({source, Row(32)}, lane);
    Iterator::Fragment fragment{};
    iterator.load(fragment);
    for (int i = 0; i < 16; ++i) output[lane * 16 + i] = fragment[i];
}

int main() {
    float* buffer;
    auto status = cudaMallocManaged(&buffer, 1024 * sizeof(float));
    assert(status == cudaSuccess);
    float* output = buffer + 512;
    for (int i = 0; i < 512; ++i) {
        buffer[i] = float(i + 1);
        output[i] = -1.f;
    }
    gather<<<1, 32>>>(buffer, output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) {
        int lane_row = 2 * (lane / 16) + lane % 2;
        int lane_col = (lane % 16) / 2;
        for (int i = 0; i < 16; ++i) {
            int row = 4 * lane_row + i / 4;
            int col = 4 * lane_col + i % 4;
            assert(output[lane * 16 + i] == float(1 + row * 32 + col));
        }
    }
    status = cudaFree(buffer);
    assert(status == cudaSuccess);
}
