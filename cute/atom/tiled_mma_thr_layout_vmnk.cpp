/* demo-meta
{
  "id": "cute.atom.tiled_mma_thr_layout_vmnk",
  "learned": false,
  "title": "TiledMMA::ThrLayoutVMNK · 读取完整 MMA 的四轴布局类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::ThrLayoutVMNK": "读取完整 MMA 的四轴布局类型"
  },
  "knowledge_points": [
    "检查 (V,M,N,K) 的四个尺寸和两个 M 位置的 lane 编号，验证第二个 atom 的 lane 从 32 开始。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.sm80_mma",
    "cute.layout.size",
    "cute.layout.make_layout",
    "cute.layout.make_shape",
    "cute.atom.get_thr_layout_vmnk",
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
    constexpr auto threads = TiledMMA::ThrLayoutVMNK{};
    static_assert(size<0>(threads) == 32 && size<1>(threads) == 2);
    static_assert(size<2>(threads) == 1 && size<3>(threads) == 1);
    static_assert(threads(0, 0, 0, 0) == 0);
    static_assert(threads(0, 1, 0, 0) == 32 && threads(31, 1, 0, 0) == 63);
}
