/* demo-meta
{
  "id": "cutlass.layout.tensor_5d_permute_02413_column_major_inverse",
  "learned": false,
  "title": "Tensor5DPermute02413ColumnMajorInverse · 恢复五维置换前的列主序地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor5DPermute02413ColumnMajorInverse": "从置换后的矩阵恢复五轴位置，并按原布局合并成行列偏移。"
  },
  "knowledge_points": [
    "逐个核对 8×90 目标坐标回到 6×120 源矩阵的位置。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_5d_permute_02413_column_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/permute.h>

int main() {
    using Permute = cutlass::layout::Tensor5DPermute02413ColumnMajorInverse<3, 4, 5>;
    const Permute by_matrix(cutlass::MatrixCoord{8, 90}, 8);
    const Permute by_pitch(cutlass::PitchLinearCoord{8, 90}, 8);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                for (int l = 0; l < 5; ++l) {
                    for (int m = 0; m < 6; ++m) {
                        const int row = i + k * 2;
                        const int column = m + (j + l * 3) * 6;
                        const int expected = (i + j * 2) + (k + (l + m * 5) * 4) * 6;
                        assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
                        assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
                    }
                }
            }
        }
    }
}
