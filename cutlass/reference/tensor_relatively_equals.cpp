/* demo-meta
{
  "id": "cutlass.reference.tensor_relatively_equals",
  "learned": false,
  "title": "TensorRelativelyEquals · 逐元素验证相对误差容差",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRelativelyEquals": "两个主机视图的范围一致时, 对每个坐标应用相对容差和近零阈值."
  },
  "knowledge_points": [
    "相同范围在宽松容差下通过. 缩小容差或改变视图范围后失败."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.reference.relatively_equal"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_compare.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float expected[]{1.f, 2.f};
    float actual[]{1.f, 2.04f};
    cutlass::TensorView<float, Row> lhs(actual, Row(2), {1, 2});
    cutlass::TensorView<float, Row> rhs(expected, Row(2), {1, 2});
    cutlass::TensorView<float, Row> short_view(expected, Row(2), {1, 1});
    assert(cutlass::reference::host::TensorRelativelyEquals(lhs, rhs, 0.05f, 0.01f));
    assert(!cutlass::reference::host::TensorRelativelyEquals(lhs, rhs, 0.001f, 0.01f));
    assert(!cutlass::reference::host::TensorRelativelyEquals(lhs, short_view, 0.05f, 0.01f));
}
