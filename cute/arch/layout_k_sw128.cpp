/* demo-meta
{
  "id": "cute.arch.layout_k_sw128",
  "learned": false,
  "title": "Layout_K_SW128_Atom · 128 字节重排的连续方向",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Layout_K_SW128_Atom": "构造 K 方向连续的共享内存布局原子"
  },
  "knowledge_points": [
    "以 float 为单位时, 连续轴有 32 个元素. K 对应第 1 轴."
  ],
  "prerequisites": [
    "cute.layout.swizzle",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    using L = GMMA::Layout_K_SW128_Atom<float>;
    static_assert(size<1>(L{}) * sizeof(float) == 128);
}
