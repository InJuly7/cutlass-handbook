/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_bmm_0213_row_major",
  "learned": false,
  "title": "Tensor4DPermuteBMM0213RowMajor · 把批次内组号合并到列坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermuteBMM0213RowMajor": "从 blockIdx.z 拆出外层批次和组内批次，将组内批次合并到目标矩阵的列维。"
  },
  "knowledge_points": [
    "每批一个 warp，核对四批 4×5 到两批 4×10 的行主序偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/layout/permute.h>

__global__ void verify() {
    using Permute = cutlass::layout::Tensor4DPermuteBMM0213RowMajor<2>;
    const Permute by_matrix(cutlass::MatrixCoord{4, 5}, 5);
    const Permute by_pitch(cutlass::PitchLinearCoord{5, 4}, 5);
    for (int element = threadIdx.x; element < 20; element += blockDim.x) {
        const int row = element / 5;
        const int column = element % 5;
        const int expected = int(blockIdx.z) / 2 * 40 + row * 10 + int(blockIdx.z) % 2 * 5 + column;
        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
        assert(by_pitch(cutlass::PitchLinearCoord{column, row}) == expected);
    }
}

int main() {
    const dim3 grid{1, 1, 4};
    verify<<<grid, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
