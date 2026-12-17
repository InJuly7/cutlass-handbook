/* demo-meta
{
  "id": "cutlass.layout.tensor_5d_permute_02413_column_major",
  "learned": false,
  "title": "Tensor5DPermute02413ColumnMajor · 按 0、2、4、1、3 重排五维列主序地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor5DPermute02413ColumnMajor": "先从矩阵行列拆出五轴。目标行合并轴 0、2，列合并轴 4、1、3。"
  },
  "knowledge_points": [
    "遍历非等长五轴，核对 6×120 到 8×90 列主序的每个偏移。"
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
    using Permute = cutlass::layout::Tensor5DPermute02413ColumnMajor<3, 4, 5>;
    const Permute by_matrix(cutlass::MatrixCoord{6, 120}, 6);
    const Permute by_pitch(cutlass::PitchLinearCoord{6, 120}, 6);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                for (int l = 0; l < 5; ++l) {
                    for (int m = 0; m < 6; ++m) {
                        const int row = i + j * 2;
                        const int column = k + (l + m * 5) * 4;
                        const int expected = (i + k * 2) + (m + (j + l * 3) * 6) * 8;
                        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
                        assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
                    }
                }
            }
        }
    }
}
