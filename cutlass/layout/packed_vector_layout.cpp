/* demo-meta
{
  "id": "cutlass.layout.packed_vector_layout",
  "learned": false,
  "title": "PackedVectorLayout · 表示紧凑的一维向量",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "PackedVectorLayout": "一维坐标直接映射为元素偏移，跨度固定为 1。"
  },
  "knowledge_points": [
    "用长度 7 的向量核对元素偏移、跨度和所需元素数。"
  ],
  "prerequisites": [
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/vector.h>

int main() {
    using Layout = cutlass::layout::PackedVectorLayout;
    const Layout::TensorCoord extent{7};
    const Layout layout = Layout::packed(extent);
    assert(layout(Layout::TensorCoord{0}) == 0);
    assert(layout(Layout::TensorCoord{6}) == 6);
    assert(layout.stride()[0] == 1);
    assert(layout.capacity(extent) == 7);
}
