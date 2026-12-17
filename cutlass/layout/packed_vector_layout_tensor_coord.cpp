/* demo-meta
{
  "id": "cutlass.layout.packed_vector_layout_tensor_coord",
  "learned": false,
  "title": "PackedVectorLayout::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "PackedVectorLayout::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "静态核对 PackedVectorLayout 的 TensorCoord 与其公开的坐标类型一致。"
  ],
  "prerequisites": [
    "cutlass.layout.packed_vector_layout"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/vector.h>

int main() {
    using PackedVectorLayout = cutlass::layout::PackedVectorLayout;
    using Coordinate = PackedVectorLayout::TensorCoord;
    static_assert(std::is_same_v<Coordinate, cutlass::Coord<1>>);
}
