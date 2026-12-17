/* demo-meta
{
  "id": "cutlass.layout.row_major_interleaved_tensor_coord",
  "learned": false,
  "title": "RowMajorInterleaved::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajorInterleaved::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 RowMajorInterleaved<2> 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.rowmajorinterleaved",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using RowMajorInterleaved = cutlass::layout::RowMajorInterleaved<2>;
    using Coordinate = RowMajorInterleaved::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::MatrixCoord>);
}
