/* demo-meta
{
  "id": "cute.layout.layout_rank",
  "learned": false,
  "title": "Layout::rank - 读取布局最外层轴数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Layout::rank": "读取布局最外层轴数"
  },
  "knowledge_points": [
    "普通二维布局与含嵌套轴的二维布局都具有 rank 2."
  ],
  "prerequisites": [
    "cute.layout.layout",
    "cute.layout.rank",
    "cute.layout.make_shape"
  ]
}
*/
#include <cute/tensor.hpp>
using namespace cute;
int main() {
    using Layout = decltype(make_layout(make_shape(_2{}, _3{})));
    using Nested = decltype(make_layout(make_shape(make_shape(_2{}, _3{}), _4{})));
    static_assert(Layout::rank == 2);
    static_assert(Nested::rank == 2);
}
