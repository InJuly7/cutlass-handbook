/* demo-meta
{
  "id": "cute.atom.tiled_mma_atom_layout_c_tv",
  "learned": false,
  "title": "TiledMMA::AtomLayoutC_TV · 读取累加原子的线程和值布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::AtomLayoutC_TV": "返回累加原子内从逻辑线程和值到输出元素偏移的布局"
  },
  "knowledge_points": [
    "SM80 16×8 乘加的原子布局使用 32 线程，每线程持有四个输出值，同一行由四个 lane 分工。"
  ],
  "prerequisites": [
    "cute.atom.tiled_mma",
    "cute.atom.sm80_mma"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    using TiledMMA = decltype(make_tiled_mma(Atom{}));
    constexpr auto output = TiledMMA::AtomLayoutC_TV{};
    static_assert(size<0>(output) == 32 && size<1>(output) == 4);
    static_assert(size<0, 0>(output) == 4);
    static_assert(output(0, 0) == 0 && output(1, 0) == 32);
}
