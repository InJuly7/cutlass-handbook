/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt",
  "learned": false,
  "title": "MmaSimt · 用 SIMT 的线程级矩阵乘组成 warp 运算",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimt": "用 SIMT 的线程级矩阵乘组成 warp 运算"
  },
  "knowledge_points": [
    "一个 warp 对每个 lane 检查四乘四的局部乘加结果，逐元素核对独立的乘积加初值。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.warp.mma_simt_policy",
    "cutlass.layout.rowmajorinterleaved"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_simt.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16, 32, 8>;
using Policy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>, cutlass::gemm::GemmShape<4, 4, 1>>;
using WarpOp = cutlass::gemm::warp::MmaSimt<Tile, float, Row, float, Col, float, Row, Policy>;

__global__ void multiply(int* verified) {
    WarpOp::FragmentA a{};
    WarpOp::FragmentB b{};
    WarpOp::FragmentC input{}, output{};
    for (int i = 0; i < 4; ++i) {
        a[i] = float(threadIdx.x + i + 1);
        b[i] = float(2 * i + 1);
    }
    for (int i = 0; i < 16; ++i) input[i] = float(i);
    WarpOp operation;
    operation(output, a, b, input);
    bool match = true;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int i = row * 4 + col;
            match &= output[i] == a[row] * b[col] + input[i];
        }
    }
    verified[threadIdx.x] = match;
}

int main() {
    int* verified;
    auto status = cudaMallocManaged(&verified, 32 * sizeof(int));
    assert(status == cudaSuccess);
    multiply<<<1, 32>>>(verified);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(verified[lane] == 1);
    status = cudaFree(verified);
    assert(status == cudaSuccess);
}
