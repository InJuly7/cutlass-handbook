/* demo-meta
{
  "id": "cutlass.reference.tensor_copy",
  "learned": false,
  "title": "TensorCopy · 在两种内存布局间按坐标复制",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorCopy": "遍历逻辑坐标, 通过各自的布局读写元素."
  },
  "knowledge_points": [
    "源按行连续, 目标按列连续. 保持每个坐标的值, 目标内存顺序随布局改变."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.layout.column_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/tensor_view.h>
#include <cutlass/util/reference/host/tensor_copy.h>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    int src[] = {1,2,3,4,5,6};
    int dst[6]{};
    cutlass::TensorView<int, Row> a(src, Row(3), {2,3});
    cutlass::TensorView<int, Col> b(dst, Col(2), {2,3});
    cutlass::reference::host::TensorCopy(b, a);
    assert(dst[0] == 1 && dst[1] == 4 && dst[2] == 2);
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col) assert(a.at({row,col}) == b.at({row,col}));
}
