/* demo-meta
{
  "id": "cute.gmma.layout_sw128_atom",
  "learned": false,
  "title": "Layout_SW128_Atom - 按主序选择 128 字节 swizzle 原子",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Layout_SW128_Atom": "按主序选择 128 字节 swizzle 原子"
  },
  "knowledge_points": [
    "K 和 MN 主序分别选择对应的布局原子类型."
  ],
  "prerequisites": [
    "cute.arch.layout_k_sw128",
    "cute.arch.layout_mn_sw128",
    "cute.gmma.major",
    "cutlass.numeric.bf16"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
using namespace cute;
int main() {
    using H = cutlass::bfloat16_t;
    static_assert(std::is_same_v<GMMA::Layout_SW128_Atom<H, GMMA::Major::K>, GMMA::Layout_K_SW128_Atom<H>>);
    static_assert(std::is_same_v<GMMA::Layout_SW128_Atom<H, GMMA::Major::MN>, GMMA::Layout_MN_SW128_Atom<H>>);
}
