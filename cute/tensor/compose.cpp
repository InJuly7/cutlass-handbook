/* demo-meta
{
  "id": "cute.tensor.compose",
  "learned": false,
  "title": "compose · 为布局或张量应用新的索引映射",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "compose": "为布局或张量应用新的索引映射"
  },
  "knowledge_points": [
    "对长度 8 的张量选取 4 个偶数槽位。写入新视图会改动原数组的对应位置。对 Layout 独立验证先算内层，再算外层。"
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto outer = make_layout(_8{},_2{});
    constexpr auto inner = make_layout(_4{},_2{});
    constexpr auto layout = outer.compose(inner);
    static_assert(layout(3) == outer(inner(3)) && layout(3) == 12);
    int values[]{0,1,2,3,4,5,6,7};
    auto view = make_tensor(values+0, make_layout(_8{}));
    auto every_other = view.compose(make_layout(_4{},_2{}));
    for (int i=0; i<4; ++i) assert(every_other(i) == 2*i);
    every_other(2) = 9;
    assert(values[4] == 9 && values[5] == 5);
}
