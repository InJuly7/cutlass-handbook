/* demo-meta
{
  "id": "cutlass.layout.column_major",
  "learned": false,
  "title": "ColumnMajor::packed · 列主序的列距",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajor::packed": "构造连续列主序布局, 列步长等于行数"
  },
  "knowledge_points": [
    "3×4 矩阵的主维步长为 3."
  ],
  "prerequisites": [
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    auto layout = cutlass::layout::ColumnMajor::packed({3, 4});
    assert(layout.stride(0) == 3);
    assert(layout({2, 3}) == 11);
}
