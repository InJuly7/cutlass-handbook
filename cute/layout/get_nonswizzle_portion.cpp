/* demo-meta
{
  "id": "cute.layout.get_nonswizzle_portion",
  "learned": false,
  "title": "get_nonswizzle_portion · 取出重排之前的布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "get_nonswizzle_portion": "从带 Swizzle 的组合布局里取出底层坐标到偏移的映射. 普通布局原样返回."
  },
  "knowledge_points": [
    "同一坐标在重排前后的偏移不同. 取出底层布局后, 对所有偏移恢复原有的计算结果."
  ],
  "prerequisites": [
    "cute.layout.swizzle"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto base = make_layout(make_shape(_4{}, _4{}), make_stride(_4{}, _1{}));
    auto swizzled = composition(Swizzle<2, 0, 2>{}, base);
    auto plain = get_nonswizzle_portion(swizzled);
    assert(swizzled(1, 0) == 5 && plain(1, 0) == 4);
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            assert(plain(row, col) == get_nonswizzle_portion(base)(row, col));
}
