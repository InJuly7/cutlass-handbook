/* demo-meta
{
  "id": "cute.atom.tile_size_mnk",
  "learned": false,
  "title": "tile_size_mnk · 读取 TiledMMA 单个轴的 tile 大小",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tile_size_mnk": "以模板索引读取 TiledMMA 的 M、N 或 K 覆盖范围, 结果可用于编译期分片."
  },
  "knowledge_points": [
    "把同一 MMA 原子沿 N 轴复制三次, 核对 M、K 保留原尺寸而 N 扩展到 24."
  ],
  "prerequisites": [
    "cute.atom.tile_shape",
    "cute.layout.layout"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    auto plan = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{},
                               Layout<Shape<_1, _3, _1>>{});
    static_assert(plan.tile_size_mnk<0>() == 16);
    static_assert(plan.tile_size_mnk<1>() == 24);
    static_assert(plan.tile_size_mnk<2>() == 16);
}
