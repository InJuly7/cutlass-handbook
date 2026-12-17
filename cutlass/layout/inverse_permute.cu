/* demo-meta
{
  "id": "cutlass.layout.inverse_permute",
  "learned": false,
  "title": "InversePermute · 由正向重排取得逆映射类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "InversePermute": "由正向重排取得逆映射类型"
  },
  "knowledge_points": [
    "对 NoPermute，逆类型仍为原类型。对 0213 行主序重排，按重排后的 6×4 形状构造逆映射并逐坐标往返。"
  ],
  "prerequisites": [
    "cutlass.layout.no_permute",
    "cutlass.layout.tensor_4d_permute_0213_row_major"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/layout/permute.h>

int main() {
    using namespace cutlass;
    using Forward = layout::Tensor4DPermute0213RowMajor<2, 3>;
    using Reverse = typename layout::InversePermute<Forward>::type;
    static_assert(std::is_same_v<typename layout::InversePermute<Reverse>::type, Forward>);
    static_assert(std::is_same_v<typename layout::InversePermute<layout::NoPermute>::type,
                                 layout::NoPermute>);

    const Forward forward(MatrixCoord{4, 6}, 6);
    const Reverse inverse_map(MatrixCoord{6, 4}, 4);
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 6; ++column) {
            const auto offset = forward(MatrixCoord{row, column});
            const MatrixCoord permuted{static_cast<int>(offset / 4), static_cast<int>(offset % 4)};
            assert(inverse_map(permuted) == row * 6 + column);
        }
    }
}
