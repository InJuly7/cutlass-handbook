/* demo-meta
{
  "id": "cutlass.layout.affine_rank_n",
  "learned": false,
  "title": "AffineRankN · 用独立的轴步长映射坐标",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRankN": "用独立的轴步长映射坐标"
  },
  "knowledge_points": [
    "用带填充的布局核对坐标 (2, 3) 的元素偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/layout/matrix.h>

int main() {
    using Layout = cutlass::layout::AffineRankN<2>;
    const Layout layout(7, 3);
    const int coordinates[]{2, 3};
    assert(layout(Layout::TensorCoord(coordinates)) == 23);
}
