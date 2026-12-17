/* demo-meta
{
  "id": "cute.atom.tiled_mma_atom_shape_mnk",
  "learned": false,
  "title": "TiledMMA::AtomShape_MNK · 读取单条 MMA 的指令形状",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::AtomShape_MNK": "读取单条 MMA 的指令形状"
  },
  "knowledge_points": [
    "沿 M 复制两份 atom 后，AtomShape_MNK 仍为 (16,8,16)，整体 MMA 的 M 维为 32。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.sm80_mma",
    "cute.layout.size",
    "cute.layout.make_layout",
    "cute.layout.make_shape",
    "cute.atom.tile_size",
    "cute.atom.tiled_mma"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using Atom = MMA_Atom<Op>;
    constexpr auto mma = make_tiled_mma(Atom{}, make_layout(make_shape(_2{}, _1{}, _1{})));
    using TiledMMA = decltype(mma);
    constexpr auto shape_mnk = TiledMMA::AtomShape_MNK{};
    static_assert(size<0>(shape_mnk) == 16 && size<1>(shape_mnk) == 8 && size<2>(shape_mnk) == 16);
    static_assert(tile_size<0>(mma) == 32);
}
