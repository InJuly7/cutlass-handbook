/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_0213_column_major",
  "learned": false,
  "title": "Tensor4DPermute0213ColumnMajor · 按列主序交换四维张量的中间轴",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermute0213ColumnMajor": "把矩阵坐标拆成四轴，交换轴 1 和轴 2，再以列主序计算目标偏移。"
  },
  "knowledge_points": [
    "核对 4×12 源矩阵到 6×8 目标矩阵的每个坐标。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.layout.pitch_linear_coord",
    "cutlass.layout.tensor_4d_permute_0213_row_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/permute.h>

int main() {
    using Permute = cutlass::layout::Tensor4DPermute0213ColumnMajor<2, 3>;
    const Permute by_matrix(cutlass::MatrixCoord{4, 12}, 4);
    const Permute by_pitch(cutlass::PitchLinearCoord{4, 12}, 4);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 4; ++l) {
                    const int row = i + j * 2;
                    const int column = k + l * 3;
                    const int expected = (i + k * 2) + (j + l * 2) * 6;
                    assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
                    assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
                }
            }
        }
    }
}
