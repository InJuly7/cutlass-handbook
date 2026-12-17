/* demo-meta
{
  "id": "cutlass.layout.matrix_shape",
  "learned": false,
  "title": "MatrixShape · 在类型中保存行列维度",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MatrixShape": "将行数和列数编码为编译期常量, 常用于分块参数."
  },
  "knowledge_points": [
    "3×5 的形状有 15 个逻辑元素."
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/matrix_shape.h>

using namespace cute;

int main() {
    using Tile = cutlass::MatrixShape<3,5>;
    static_assert(Tile::kRow == 3 && Tile::kColumn == 5);
}
