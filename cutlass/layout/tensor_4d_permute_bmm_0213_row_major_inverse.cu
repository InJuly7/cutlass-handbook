/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_bmm_0213_row_major_inverse",
  "learned": false,
  "title": "Tensor4DPermuteBMM0213RowMajorInverse · 从列坐标恢复组内批次",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermuteBMM0213RowMajorInverse": "由列坐标拆出组内批次并与 blockIdx.z 合成原始批次号。"
  },
  "knowledge_points": [
    "每批一个 warp，核对两批 4×10 坐标回到四批 4×5 的行主序偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_4d_permute_bmm_0213_row_major"
  ]
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/layout/permute.h>

__global__ void verify() {
    using Permute = cutlass::layout::Tensor4DPermuteBMM0213RowMajorInverse<2>;
    const Permute by_matrix(cutlass::MatrixCoord{4, 10}, 10);
    const Permute by_pitch(cutlass::PitchLinearCoord{10, 4}, 10);
    for (int element = threadIdx.x; element < 40; element += blockDim.x) {
        const int row = element / 10;
        const int column = element % 10;
        const int expected = (int(blockIdx.z) * 2 + column / 5) * 20 + row * 5 + column % 5;
        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
        assert(by_pitch(cutlass::PitchLinearCoord{column, row}) == expected);
    }
}

int main() {
    const dim3 grid{1, 1, 2};
    verify<<<grid, 32>>>();
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
