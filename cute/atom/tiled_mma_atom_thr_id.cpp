/* demo-meta
{
  "id": "cute.atom.tiled_mma_atom_thr_id",
  "learned": false,
  "title": "TiledMMA::AtomThrID · 读取单条 MMA 的局部参与者布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::AtomThrID": "读取单条 MMA 的局部参与者布局"
  },
  "knowledge_points": [
    "单条 SM80 atom 的局部布局枚举 32 个 lane，复制 atom 沿 M 排列时每个 atom 仍然各有 32 个 lane。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.sm80_mma",
    "cute.layout.size",
    "cute.layout.make_layout",
    "cute.layout.make_shape",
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
    using TiledMMA = decltype(make_tiled_mma(Atom{}, make_layout(make_shape(_2{}, _1{}, _1{}))));
    constexpr auto lanes = TiledMMA::AtomThrID{};
    static_assert(size(lanes) == 32 && lanes(0) == 0 && lanes(31) == 31);
}
