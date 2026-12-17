/* demo-meta
{
  "id": "cutlass.layout.make_tensor_ref",
  "learned": false,
  "title": "cutlass::make_TensorRef · 推导指针和布局对应的 TensorRef",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::make_TensorRef": "根据带元素类型的指针和布局值构造非拥有的 TensorRef."
  },
  "knowledge_points": [
    "同一指针绑定行主序和列主序布局. 验证同一逻辑坐标落在两个不同的地址上."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_ref.h>

int main() {
    int storage[]{0, 1, 2, 3, 4, 5};
    auto row = cutlass::make_TensorRef(storage, cutlass::layout::RowMajor(3));
    auto col = cutlass::make_TensorRef(storage, cutlass::layout::ColumnMajor(2));
    assert(row.at({1, 1}) == 4);
    assert(col.at({1, 1}) == 3);
    col.at({1, 1}) = 17;
    assert(storage[3] == 17);
}
