/* demo-meta
{
  "id": "cute.atom.tile_shape",
  "learned": false,
  "title": "tile_shape · 查询 TiledMMA 的 M、N、K 覆盖",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tile_shape": "由 MMA 原子的形状、线程分块和可选置换求得逻辑 tile 的 M、N、K."
  },
  "knowledge_points": [
    "同一 16×8×16 原子沿 N 放两个线程组, 查询结果只扩大 N 维."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.layout.get",
    "cute.layout.shape"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    auto plan = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{},
                               Layout<Shape<_1, _2, _1>>{});
    auto dimensions = tile_shape(plan);
    static_assert(get<0>(dimensions) == 16);
    static_assert(get<1>(dimensions) == 16);
    static_assert(get<2>(dimensions) == 16);
}
