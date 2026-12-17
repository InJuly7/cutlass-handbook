/* demo-meta
{
  "id": "cute.atom.thr_size",
  "learned": false,
  "title": "thr_size · 读取 TiledMMA 的总线程数和单轴线程数",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "thr_size": "读取 TiledMMA 的总线程数和单轴线程数"
  },
  "knowledge_points": [
    "单 warp 的乘加布局总线程数为 32，V 轴占一个 warp，M 复制轴大小为 1。"
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.atom.sm80_mma",
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto tiled = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    static_assert(thr_size(tiled) == 32);
    static_assert(thr_size<0>(tiled) == 32 && thr_size<1>(tiled) == 1);
}
