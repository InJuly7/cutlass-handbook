/* demo-meta
{
  "id": "cute.atom.tile_size",
  "learned": false,
  "title": "tile_size · 区分线程数和覆盖范围",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "tile_size": "读取乘加布局在指定轴上覆盖的元素数"
  },
  "knowledge_points": [
    "size 给出参与线程数. tile_size<0>, <1>, <2> 分别读取 M, N, K. 两种布局的 M 都是 32, 线程数分别为 64 和 128."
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
    auto scores = make_tiled_mma(MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>{},
        make_layout(Shape<_2,_1,_1>{}, LayoutRight{}));
    auto output = make_tiled_mma(MMA_Atom<SM80_16x8x8_F32F16F16F32_TN>{},
        make_layout(Shape<_2,_2,_1>{}, LayoutRight{}));
    static_assert(size(scores) == 64 && size(output) == 128);
    static_assert(tile_size<0>(scores) == 32 && tile_size<0>(output) == 32);
    static_assert(tile_size<1>(scores) == 8 && tile_size<1>(output) == 16);
    static_assert(tile_size<2>(scores) == 16 && tile_size<2>(output) == 8);
}
