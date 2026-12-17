/* demo-meta
{
  "id": "cutlass.reference.tensor_relative_error_metric",
  "learned": false,
  "title": "TensorRelativeErrorMetric · 按参考张量范数归一化误差",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorRelativeErrorMetric": "计算差值的二范数与参考张量二范数之比."
  },
  "knowledge_points": [
    "在参考范数非零时核对 1/5 的误差. 交换实参后分母改变, 验证参考张量的位置."
  ],
  "prerequisites": [
    "cutlass.reference.tensor_norm"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_conversion.h>
#include <cmath>
#include <cutlass/util/reference/host/error_metrics.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float observed[]{3.f, 5.f};
    float baseline[]{3.f, 4.f};
    cutlass::TensorView<float, Row> actual(observed, Row(2), {1, 2});
    cutlass::TensorView<float, Row> reference(baseline, Row(2), {1, 2});

    auto error = cutlass::reference::host::TensorRelativeErrorMetric(actual, reference);
    auto reversed = cutlass::reference::host::TensorRelativeErrorMetric(reference, actual);
    assert(std::abs(error - 0.2) < 1e-12);
    assert(std::abs(reversed - 1/std::sqrt(34.0)) < 1e-12);
}
