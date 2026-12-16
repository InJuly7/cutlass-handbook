/* demo-meta
{
  "id": "cute.layout.swizzle",
  "learned": false,
  "title": "Swizzle · 按位重排偏移",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Swizzle": "用一组偏移位异或另一组位, 改变元素的存放位置"
  },
  "knowledge_points": [
    "composition 先算布局再变换偏移",
    "Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞"
  ],
  "prerequisites": [
    "cute.layout.composition",
    "cute.layout.gen_row_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto base = make_layout(make_shape(_4{}, _4{}), GenRowMajor{});
    auto layout = composition(Swizzle<2, 0, 2>{}, base);
    bool seen[16]{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int offset = layout(i, j);
            assert(offset == 4 * i + (i ^ j));
            assert(!seen[offset]);
            seen[offset] = true;
        }
}
