/* demo-meta
{
  "id": "cutlass.layout.tensor_4d_permute_0213_column_major_inverse",
  "learned": false,
  "title": "Tensor4DPermute0213ColumnMajorInverse · 恢复四维中间轴置换前的列主序地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor4DPermute0213ColumnMajorInverse": "用交换后的维长构造逆布局，将坐标映射回原矩阵的列主序地址。"
  },
  "knowledge_points": [
    "逐个核对 6×8 坐标到原 4×12 的偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_4d_permute_0213_column_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/permute.h>

int main() {
    using Permute = cutlass::layout::Tensor4DPermute0213ColumnMajorInverse<2, 3>;
    const Permute by_matrix(cutlass::MatrixCoord{6, 8}, 6);
    const Permute by_pitch(cutlass::PitchLinearCoord{6, 8}, 6);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 4; ++l) {
                    const int row = i + k * 2;
                    const int column = j + l * 2;
                    const int expected = (i + j * 2) + (k + l * 3) * 4;
                    assert(by_matrix(cutlass::MatrixCoord{row, column}) == expected);
                    assert(by_pitch(cutlass::PitchLinearCoord{row, column}) == expected);
                }
            }
        }
    }
}
