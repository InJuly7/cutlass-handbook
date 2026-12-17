/* demo-meta
{
  "id": "cute.layout.stride",
  "learned": false,
  "title": "stride · 读取某一轴的步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "stride": "读取指定轴的步长"
  },
  "knowledge_points": [
    "stride<0> 对应行步长, stride<1> 对应列步长."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto layout = make_layout(make_shape(3, 4), make_stride(5, 1));
    static_assert(stride<0>(layout) == 5);
    static_assert(stride<1>(layout) == 1);
}
