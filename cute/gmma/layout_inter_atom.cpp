/* demo-meta
{
  "id": "cute.gmma.layout_inter_atom",
  "learned": false,
  "title": "Layout_INTER_Atom · 按主序选择无 swizzle 的交错原子",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Layout_INTER_Atom": "按主序选择无 swizzle 的交错原子"
  },
  "knowledge_points": [
    "K 和 MN 主序分别选择对应的布局原子类型。"
  ],
  "prerequisites": [
    "cute.arch.layout_k_inter_atom",
    "cute.arch.layout_mn_inter_atom",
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
    static_assert(std::is_same_v<GMMA::Layout_INTER_Atom<H, GMMA::Major::K>, GMMA::Layout_K_INTER_Atom<H>>);
    static_assert(std::is_same_v<GMMA::Layout_INTER_Atom<H, GMMA::Major::MN>, GMMA::Layout_MN_INTER_Atom<H>>);
}
