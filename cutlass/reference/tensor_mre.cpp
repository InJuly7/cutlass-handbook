/* demo-meta
{
  "id": "cutlass.reference.tensor_mre",
  "learned": false,
  "title": "TensorMRE · 核对固定版本的逐元素误差",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorMRE": "手册锁定的 CUTLASS 按 abs(lhs - rhs / (rhs + 1e-6)) 计算各元素项, 再取平均."
  },
  "knowledge_points": [
    "用同一份非零张量调用, 观察该版本的结果可大于零. 检查不同形状时返回 -1."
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
    constexpr double epsilon = 1e-6;
    double expected = (std::abs(4.0 - 4.0 / (4.0 + epsilon)) +
                       std::abs(1.0 - 1.0 / (1.0 + epsilon))) / 2.0;
    auto measured = cutlass::reference::host::TensorMRE(lhs, lhs);
    assert(measured > 0.0 && std::abs(measured - expected) < 1e-12);
    assert(cutlass::reference::host::TensorMRE(lhs, short_view) == -1.0);
}
