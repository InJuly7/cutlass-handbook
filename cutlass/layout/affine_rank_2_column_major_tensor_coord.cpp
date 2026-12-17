/* demo-meta
{
  "id": "cutlass.layout.affine_rank_2_column_major_tensor_coord",
  "learned": false,
  "title": "AffineRank2ColumnMajor::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRank2ColumnMajor::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 AffineRank2ColumnMajor 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_2_column_major",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using AffineRank2ColumnMajor = cutlass::layout::AffineRank2ColumnMajor;
    using Coordinate = AffineRank2ColumnMajor::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::MatrixCoord>);
}
