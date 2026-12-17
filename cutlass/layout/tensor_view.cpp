/* demo-meta
{
  "id": "cutlass.layout.tensor_view",
  "learned": false,
  "title": "TensorView · 为矩阵引用加上逻辑范围",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorView": "在指针和布局之外保存 extent, 可对坐标执行包含判断."
  },
  "knowledge_points": [
    "两行三列的视图用行距 5, (1,2) 有效且写入偏移 7, (0,3) 越界."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/tensor_view.h>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    int storage[10]{};
    cutlass::TensorView<int, Row> view(storage, Row(5), {2, 3});
    assert(view.contains({1,2}) && !view.contains({0,3}));
    view.at({1,2}) = 17;
    assert(storage[7] == 17);
}
