/* demo-meta
{
  "id": "cutlass.layout.tensor_5d_permute_20314_row_major",
  "learned": false,
  "title": "Tensor5DPermute20314RowMajor · 按 2、0、3、1、4 重排五维行主序地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor5DPermute20314RowMajor": "先从矩阵行列拆出五轴。目标行合并轴 2、0，列合并轴 3、1、4。"
  },
  "knowledge_points": [
    "遍历非等长五轴，核对 6×120 到 8×90 行主序的每个偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/permute.h>

int main() {
    using Permute = cutlass::layout::Tensor5DPermute20314RowMajor<3, 4, 5>;
    const Permute by_matrix(cutlass::MatrixCoord{6, 120}, 120);
    const Permute by_pitch(cutlass::PitchLinearCoord{120, 6}, 120);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                for (int l = 0; l < 5; ++l) {
                    for (int m = 0; m < 6; ++m) {
                        const int row = i * 3 + j;
                        const int column = (k * 5 + l) * 6 + m;
                        const int expected = (k * 2 + i) * 90 + ((l * 3 + j) * 6 + m);
                        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
                        assert(by_pitch(cutlass::PitchLinearCoord{column, row}) == expected);
                    }
                }
            }
        }
    }
}
