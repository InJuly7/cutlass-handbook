/* demo-meta
{
  "id": "cutlass.layout.tensor_ref",
  "learned": false,
  "title": "TensorRef · 把指针与矩阵布局一起传递",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRef": "引用外部存储并用布局解释坐标. 主维步长以元素为单位, 引用不保存矩阵边界."
  },
  "knowledge_points": [
    "行距为 5 时 (1,2) 引用偏移 7, 写入可从原数组读到."
  ],
  "prerequisites": [
    "cutlass.layout.row_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/tensor_ref.h>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    int storage[10]{};
    using Row = cutlass::layout::RowMajor;
    cutlass::TensorRef<int, Row> ref(storage, Row(5));
    ref.at({1, 2}) = 13;
    assert(storage[7] == 13);
}
