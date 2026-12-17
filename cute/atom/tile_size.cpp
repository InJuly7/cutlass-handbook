/* demo-meta
{
  "id": "cute.atom.tile_size",
  "learned": false,
  "title": "tile_size · 读取三个轴的覆盖范围",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tile_size": "读取乘加布局在指定轴上覆盖的元素数"
  },
  "knowledge_points": [
    "一个 warp 覆盖 16×8 的输出和长度 16 的归约轴."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    static_assert(tile_size<0>(mma) == 16);
    static_assert(tile_size<1>(mma) == 8);
    static_assert(tile_size<2>(mma) == 16);
}
