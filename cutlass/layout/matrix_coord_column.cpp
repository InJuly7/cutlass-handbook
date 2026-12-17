/* demo-meta
{
  "id": "cutlass.layout.matrix_coord_column",
  "learned": false,
  "title": "MatrixCoord::column · 读取或修改列坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MatrixCoord::column": "通过列坐标访问器取得对应分量的引用"
  },
  "knowledge_points": [
    "用列坐标表示卷积的宽度步长。通过可写引用更新列步长，再用只读视图核对列步长已更新且行步长保持原值。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.layout.matrix_coord_index"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/matrix_coord.h>

int main() {
    using MatrixCoord = cutlass::MatrixCoord;
    using Index = MatrixCoord::Index;
    MatrixCoord conv_step(2, 3);
    const MatrixCoord& view = conv_step;
    static_assert(std::is_same_v<decltype(conv_step.column()), Index&>);
    static_assert(std::is_same_v<decltype(view.column()), const Index&>);
    assert(view.column() == 3);
    conv_step.MatrixCoord::column() = 5;
    assert(view.row() == 2 && view.column() == 5);
}
