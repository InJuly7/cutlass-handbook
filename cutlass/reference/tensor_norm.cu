/* demo-meta
{
  "id": "cutlass.reference.tensor_norm",
  "learned": false,
  "title": "TensorNorm · 求逻辑张量的二范数",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorNorm": "在主机端累加视图中元素的模平方并开方. 布局决定哪些存储位置被纳入计算."
  },
  "knowledge_points": [
    "两行两列的视图只包含 3、4、0、-12, 跳过行尾填充后范数为 13."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/reference/host/tensor_reduce.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float storage[]{3.f, 4.f, 91.f, 0.f, -12.f, 92.f};
    cutlass::TensorView<float, Row> matrix(storage, Row(3), {2, 2});
    auto norm = cutlass::reference::host::TensorNorm(matrix);
    assert(norm == 13.0);
}
