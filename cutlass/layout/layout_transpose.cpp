/* demo-meta
{
  "id": "cutlass.layout.layout_transpose",
  "learned": false,
  "title": "LayoutTranspose · 在类型层面切换行列布局",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "LayoutTranspose": "这是布局类型映射. 行主序与列主序互为转置类型."
  },
  "knowledge_points": [
    "交换行列观察口径后, 相同元素仍落在原偏移."
  ],
  "prerequisites": [
    "cutlass.layout.column_major",
    "cutlass.layout.row_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = typename cutlass::layout::LayoutTranspose<Row>::type;
    static_assert(std::is_same_v<Col, cutlass::layout::ColumnMajor>);
    auto rows = Row::packed({2,3});
    auto cols = Col::packed({3,2});
    assert(rows({1,2}) == cols({2,1}));
}
