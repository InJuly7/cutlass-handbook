/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_0213_row_major",
  "learned": false,
  "title": "Tensor4DPermute0213RowMajor · 交换四维分解的两个中间轴",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermute0213RowMajor": "交换四维分解的两个中间轴"
  },
  "knowledge_points": [
    "将 4×6 矩阵分解成 2×2×3×2，重排后按 6×4 行主序寻址。核对每个坐标及两种坐标接口。"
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
    using Permute = cutlass::layout::Tensor4DPermute0213RowMajor<2, 3>;
    const Permute by_matrix(cutlass::MatrixCoord{4, 6}, 6);
    const Permute by_pitch(cutlass::PitchLinearCoord{6, 4}, 6);
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 6; ++column) {
            const int expected = (row / 2 * 3 + column / 2) * 4 + row % 2 * 2 + column % 2;
            assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
            assert(by_pitch(cutlass::PitchLinearCoord{column, row}) == expected);
        }
    }
}
