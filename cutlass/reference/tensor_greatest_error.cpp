/* demo-meta
{
  "id": "cutlass.reference.tensor_greatest_error",
  "learned": false,
  "title": "TensorGreatestError · 读取最大绝对误差",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorGreatestError": "在相同范围的两个视图中搜索最大的逐元素绝对误差."
  },
  "knowledge_points": [
    "验证两个方向上最大绝对误差均为 3, 并检查形状不符的返回值."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_compare.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float baseline[]{4.f, 1.f, -500.f};
    cutlass::TensorView<float, Row> lhs(baseline, Row(3), {1, 2});
    cutlass::TensorView<float, Row> short_view(baseline, Row(3), {1, 1});
    float actual[]{2.f, 4.f, 500.f};
    cutlass::TensorView<float, Row> rhs(actual, Row(3), {1, 2});
    assert(cutlass::reference::host::TensorGreatestError(lhs, rhs) == 3.0);
    assert(cutlass::reference::host::TensorGreatestError(rhs, lhs) == 3.0);
    assert(cutlass::reference::host::TensorGreatestError(lhs, short_view) == -1.0);
}
