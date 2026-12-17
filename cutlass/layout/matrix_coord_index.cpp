/* demo-meta
{
  "id": "cutlass.layout.matrix_coord_index",
  "learned": false,
  "title": "MatrixCoord::Index · 构造有符号的行列坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MatrixCoord::Index": "构造有符号的行列坐标"
  },
  "knowledge_points": [
    "用两个有符号 Index 构造矩阵坐标，验证负行坐标可用于表达相对位移。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/matrix_coord.h>

int main() {
    using MatrixCoord = cutlass::MatrixCoord;
    using Index = MatrixCoord::Index;
    static_assert(std::is_same_v<Index, int>);
    const MatrixCoord delta(Index{-2}, Index{17});
    assert(delta.row() == -2 && delta.column() == 17);
}
