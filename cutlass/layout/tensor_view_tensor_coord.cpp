/* demo-meta
{
  "id": "cutlass.layout.tensor_view_tensor_coord",
  "learned": false,
  "title": "TensorView::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorView::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "按列主序构造 2×3 视图，用 TensorCoord 指定范围和位置，核对 (1, 2) 写入偏移 5。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.layout.tensor_ref_tensor_coord",
    "cutlass.layout.column_major_tensor_coord"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_view.h>

int main() {
    using Layout = cutlass::layout::ColumnMajor;
    using TensorView = cutlass::TensorView<float, Layout>;
    using Coordinate = TensorView::TensorCoord;
    static_assert(std::is_same_v<Coordinate, Layout::TensorCoord>);

    float storage[6]{};
    const Coordinate extent{2, 3};
    TensorView view(storage, Layout(2), extent);
    view.at(Coordinate{1, 2}) = 17.0f;
    assert(storage[5] == 17.0f && storage[4] == 0.0f);
}
