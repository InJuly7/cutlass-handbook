/* demo-meta
{
  "id": "cute.layout.get_swizzle_portion",
  "learned": false,
  "title": "get_swizzle_portion · 区分组合布局的 Swizzle 和恒等重排",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "get_swizzle_portion": "区分组合布局的 Swizzle 和恒等重排"
  },
  "knowledge_points": [
    "对元布局检查偏移 64 不变。对显式 Swizzle 布局检查提取的重排把偏移 64 变为 72。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.swizzle",
    "cute.layout.composition",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto base = make_layout(Shape<_128>{});
    constexpr auto simple = get_swizzle_portion(base);
    constexpr auto composed = composition(Swizzle<2,3,3>{},base);
    constexpr auto shuffle = get_swizzle_portion(composed);
    static_assert(simple(_64{}) == 64 && shuffle(_64{}) == 72);
}
