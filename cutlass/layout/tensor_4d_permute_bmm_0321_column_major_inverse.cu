/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_bmm_0321_column_major_inverse",
  "learned": false,
  "title": "Tensor4DPermuteBMM0321ColumnMajorInverse · 从行坐标恢复组内批次",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermuteBMM0321ColumnMajorInverse": "由行坐标拆出组内批次并与 blockIdx.z 合成原始批次号。"
  },
  "knowledge_points": [
    "每批一个 warp，核对两批 8×5 坐标回到四批 4×5 的列主序偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_4d_permute_bmm_0321_column_major"
  ]
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/layout/permute.h>

__global__ void verify() {
    using Permute = cutlass::layout::Tensor4DPermuteBMM0321ColumnMajorInverse<2>;
    const Permute by_matrix(cutlass::MatrixCoord{8, 5}, 8);
    const Permute by_pitch(cutlass::PitchLinearCoord{8, 5}, 8);
    for (int element = threadIdx.x; element < 40; element += blockDim.x) {
        const int row = element / 5;
        const int column = element % 5;
        const int expected = (int(blockIdx.z) * 2 + row / 4) * 20 + column * 4 + row % 4;
        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
        assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
    }
}

int main() {
    const dim3 grid{1, 1, 2};
    verify<<<grid, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
