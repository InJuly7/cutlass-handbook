/* demo-meta
{
  "id": "cutlass.layout.column_major_interleaved_tensor_coord",
  "learned": false,
  "title": "ColumnMajorInterleaved::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajorInterleaved::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 ColumnMajorInterleaved<2> 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.columnmajorinterleaved",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using ColumnMajorInterleaved = cutlass::layout::ColumnMajorInterleaved<2>;
    using Coordinate = ColumnMajorInterleaved::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::MatrixCoord>);
}
