/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator_canonical",
  "learned": false,
  "title": "MmaTensorOpMultiplicandTileIteratorCanonical · 从标准行主序矩阵装入 TensorOp 的 A 片段",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOpMultiplicandTileIteratorCanonical": "从标准行主序矩阵装入 TensorOp 的 A 片段"
  },
  "knowledge_points": [
    "一个 warp 从 16×16 的 A tile 装入 FP16 片段，按 lane 与行八元组的关系逐项核对。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.operand",
    "cutlass.numeric.half_t"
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
using Iterator = cutlass::gemm::warp::MmaTensorOpMultiplicandTileIteratorCanonical<
    Tile, cutlass::gemm::Operand::kA, Half, Row, Tile, 1>;

__global__ void gather(Half* source, int* output) {
    int lane = threadIdx.x;
    Iterator iterator({source, Row(16)}, lane);
    Iterator::Fragment fragment{};
    iterator.load(fragment);
    for (int i = 0; i < 8; ++i) output[lane * 8 + i] = int(float(fragment[i]));
}

int main() {
    Half* source;
    int* output;
    auto status = cudaMallocManaged(&source, 256 * sizeof(Half));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&output, 256 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 256; ++i) source[i] = Half(float(i));
    gather<<<1, 32>>>(source, output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < 8; ++i) {
            int row = lane / 4 + ((i / 2) % 2) * 8;
            int col = (lane % 4) * 2 + (i / 4) * 8 + i % 2;
            assert(output[lane * 8 + i] == row * 16 + col);
        }
    }
    status = cudaFree(output);
    assert(status == cudaSuccess);
    status = cudaFree(source);
    assert(status == cudaSuccess);
}
