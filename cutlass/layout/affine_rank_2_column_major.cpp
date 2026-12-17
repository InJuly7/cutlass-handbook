/* demo-meta
{
  "id": "cutlass.layout.affine_rank_2_column_major",
  "learned": false,
  "title": "AffineRank2ColumnMajor · 以列主序默认值建立二维仿射布局",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AffineRank2ColumnMajor": "以列主序默认值建立二维仿射布局"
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
    const cutlass::layout::AffineRank2ColumnMajor layout(7);
    assert(layout({2, 3}) == 23);
}
