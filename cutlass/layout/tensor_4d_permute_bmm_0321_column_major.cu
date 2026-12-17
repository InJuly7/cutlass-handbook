/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_bmm_0321_column_major",
  "learned": false,
  "title": "Tensor4DPermuteBMM0321ColumnMajor · 把批次内组号合并到行坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermuteBMM0321ColumnMajor": "从 blockIdx.z 拆出外层批次和组内批次，将组内批次合并到目标矩阵的行维。"
  },
  "knowledge_points": [
    "每批一个 warp，核对四批 4×5 到两批 8×5 的列主序偏移。"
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
    using Permute = cutlass::layout::Tensor4DPermuteBMM0321ColumnMajor<2>;
    const Permute by_matrix(cutlass::MatrixCoord{4, 5}, 4);
    const Permute by_pitch(cutlass::PitchLinearCoord{4, 5}, 4);
    for (int element = threadIdx.x; element < 20; element += blockDim.x) {
        const int row = element / 5;
        const int column = element % 5;
        const int expected = int(blockIdx.z) / 2 * 40 + column * 8 + int(blockIdx.z) % 2 * 4 + row;
        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
        assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
    }
}

int main() {
    const dim3 grid{1, 1, 4};
    verify<<<grid, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
