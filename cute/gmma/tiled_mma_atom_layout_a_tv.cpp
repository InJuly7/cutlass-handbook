/* demo-meta
{
  "id": "cute.gmma.tiled_mma_atom_layout_a_tv",
  "learned": false,
  "title": "TiledMMA::AtomLayoutA_TV · 核对 Hopper 寄存器 A 的映射",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::AtomLayoutA_TV": "从分块乘加读取原子 A 的线程和值布局"
  },
  "knowledge_points": [
    "64×64×16 FP16 寄存器 A 的分块乘加保留 128×8 的原子布局，类型等于 GMMA::ALayout_64x16。"
  ],
  "prerequisites": [
    "cute.atom.tiled_mma",
    "cute.gmma.alayout_64x16",
    "cute.gmma.major",
    "cute.gmma.mma_64x64x16_f32f16f16_rs"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Op = GMMA::MMA_64x64x16_F32F16F16_RS<GMMA::Major::K, GMMA::Major::MN>;
    using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Op>{}));
    using Input = typename TiledMMA::AtomLayoutA_TV;
    static_assert(is_same_v<Input, GMMA::ALayout_64x16>);
    static_assert(size<0>(Input{}) == 128 && size<1>(Input{}) == 8);
}
