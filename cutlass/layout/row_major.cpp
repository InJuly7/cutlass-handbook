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
    "3×4 矩阵的主维步长为 4.",
    "显式传入带填充的行距 6，核对坐标 (2, 3) 的偏移。"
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

    const cutlass::layout::RowMajor padded(6);
    assert(padded.stride(0) == 6);
    assert(padded({2, 3}) == 15);
}
