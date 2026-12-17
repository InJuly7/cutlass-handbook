/* demo-meta
{
  "id": "cutlass.layout.row_major_tensor_coord",
  "learned": false,
  "title": "RowMajor::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajor::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 RowMajor 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using RowMajor = cutlass::layout::RowMajor;
    using Coordinate = RowMajor::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::MatrixCoord>);
}
