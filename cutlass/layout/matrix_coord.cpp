/* demo-meta
{
  "id": "cutlass.layout.matrix_coord",
  "learned": false,
  "title": "MatrixCoord · 保存矩阵的行列坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MatrixCoord": "按行、列顺序保存两个整数, 用命名访问器区分轴."
  },
  "knowledge_points": [
    "行号为 2, 列号为 5. 坐标本身不表示线性偏移."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/matrix_coord.h>

using namespace cute;

int main() {
    cutlass::MatrixCoord p(2, 5);
    assert(p.row() == 2 && p.column() == 5);
}
