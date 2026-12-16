/* demo-meta
{
  "id": "cute.arch.cacheglobal_atom",
  "learned": false,
  "title": "组合 · 从位布局推导一次异步搬运的元素数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "一个线程的一次 .cg 访问有 128 位. Copy_Atom 将它解释为 8 个 half, 一个 warp 共搬运 512 字节. 这里只验证类型和布局."
  ],
  "prerequisites": [
    "cute.arch.cp_async_cacheglobal",
    "cute.atom.copy_atom",
    "cute.tensor.uint128"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Op = SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>;
    using Traits = Copy_Traits<Op>;
    using Atom = Copy_Atom<Traits, cutlass::half_t>;
    static_assert(size(Traits::ThrID{}) == 1);
    static_assert(size<1>(Traits::SrcLayout{}) == 128);
    static_assert(Atom::NumValSrc == 8 && Atom::NumValDst == 8);
    static_assert(32 * Atom::NumValSrc * sizeof(cutlass::half_t) == 512);
}
