/* demo-meta
{
  "id": "cutlass.layout.rowmajorinterleaved",
  "learned": false,
  "title": "RowMajorInterleaved · 每两行交错存储",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajorInterleaved": "按固定组宽将相邻行交错, 以组为单位推进主维步长."
  },
  "knowledge_points": [
    "组宽为 2, (1,1) 的偏移为 3, 沿未交错轴推进 1 会跨 2 个元素."
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using LayoutPolicy = cutlass::layout::RowMajorInterleaved<2>;
    auto grid = LayoutPolicy::packed({6,6});
    assert(grid({1,1}) == 3);
    assert(grid({1, 4}) == 9);
}
