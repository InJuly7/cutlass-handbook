/* demo-meta
{
  "id": "cutlass.layout.row_major",
  "learned": false,
  "title": "RowMajor::packed · 行主序的行距",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "RowMajor::packed": "由矩阵形状构造连续行主序布局, 行步长等于列数"
  },
  "knowledge_points": [
    "3×4 矩阵的主维步长为 4."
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
    auto layout = cutlass::layout::RowMajor::packed({3, 4});
    assert(layout.stride(0) == 4);
    assert(layout({2, 3}) == 11);
}
