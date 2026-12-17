/* demo-meta
{
  "id": "cutlass.reference.tensor_equals",
  "learned": false,
  "title": "TensorEquals · 逐坐标核对结果",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorEquals": "按 TensorView 的逻辑范围访问元素."
  },
  "knowledge_points": [
    "行距分别为 5 和 3 的视图按逻辑坐标比较. 改一项后不再相等."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/tensor_compare.h>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    int storage[10]{};
    cutlass::TensorView<int, Row> view(storage, Row(5), {2,3});
    int other[6]{};
    cutlass::TensorView<int, Row> dense(other, Row(3), {2,3});
    assert(cutlass::reference::host::TensorEquals(view, dense));
    dense.at({1,2}) = 1;
    assert(!cutlass::reference::host::TensorEquals(view, dense));
}
