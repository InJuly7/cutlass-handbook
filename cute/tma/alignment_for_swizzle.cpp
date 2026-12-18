/* demo-meta
{
  "id": "cute.tma.alignment_for_swizzle",
  "learned": false,
  "title": "alignment_for_swizzle · 计算重排布局的基址对齐",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "alignment_for_swizzle": "按 Swizzle 的位域范围推导所需对齐. 可直接传 Swizzle 或带重排的布局."
  },
  "knowledge_points": [
    "Swizzle<2,3,3> 涉及低 8 位范围, 所需对齐为 256 字节."
  ],
  "prerequisites": [
    "cute.layout.swizzle"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/detail/layout.hpp>

using namespace cute;

int main() {
    auto swizzle = Swizzle<2, 3, 3>{};
    auto block = make_layout(make_shape(_8{}, _32{}));
    static_assert(cutlass::detail::alignment_for_swizzle(swizzle) == 256);
    static_assert(cutlass::detail::alignment_for_swizzle(composition(swizzle, block)) == 256);
}
