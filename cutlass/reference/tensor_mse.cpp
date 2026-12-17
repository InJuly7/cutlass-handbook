/* demo-meta
{
  "id": "cutlass.reference.tensor_mse",
  "learned": false,
  "title": "TensorMSE · 计算平均平方误差",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorMSE": "按两份逻辑视图的相同坐标计算差值平方, 对全部元素取平均."
  },
  "knowledge_points": [
    "相同值的误差为零. 核对差值为 2 和 3 时的平均平方误差, 以及形状不符的返回值."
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
    assert(cutlass::reference::host::TensorMSE(lhs, lhs) == 0.0);
    assert(cutlass::reference::host::TensorMSE(lhs, rhs) == 6.5);
    assert(cutlass::reference::host::TensorMSE(lhs, short_view) == -1.0);
}
