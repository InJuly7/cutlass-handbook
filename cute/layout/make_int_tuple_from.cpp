/* demo-meta
{
  "id": "cute.layout.make_int_tuple_from",
  "learned": false,
  "title": "make_int_tuple_from · 只填充布局类型中的动态槽位",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_int_tuple_from": "只填充布局类型中的动态槽位"
  },
  "knowledge_points": [
    "以固定首 stride 1 的嵌套步长为模板。两个运行期参数按先深度后顺序填入，静态常量保留。"
  ],
  "prerequisites": [
    "cute.layout.stride_type",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using LayoutStride = Stride<_1,Stride<int,_4>,int>;
    constexpr auto filled = make_int_tuple_from<LayoutStride>(8,32);
    static_assert(get<0>(filled) == 1 && get<1,0>(filled) == 8);
    static_assert(get<1,1>(filled) == 4 && get<2>(filled) == 32);
}
