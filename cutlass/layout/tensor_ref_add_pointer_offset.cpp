/* demo-meta
{
  "id": "cutlass.layout.tensor_ref_add_pointer_offset",
  "learned": false,
  "title": "TensorRef::add_pointer_offset · 按元素调整引用的基地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRef::add_pointer_offset": "按元素调整引用的基地址"
  },
  "knowledge_points": [
    "正负偏移都以元素计数，原行距保持有效。修改引用中的坐标会写入调整后对应的数组位置。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_ref.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using TensorRef = cutlass::TensorRef<int, Row>;
    int storage[14]{};
    TensorRef ref(storage, Row(5));
    ref.TensorRef::add_pointer_offset(3);
    ref.at({1, 2}) = 47;
    assert(storage[10] == 47);
    ref.TensorRef::add_pointer_offset(-2);
    ref.at({0, 1}) = 29;
    assert(storage[2] == 29);
}
