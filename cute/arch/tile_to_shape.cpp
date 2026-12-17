/* demo-meta
{
  "id": "cute.arch.tile_to_shape",
  "learned": false,
  "title": "tile_to_shape · 扩展布局到指定形状",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tile_to_shape": "将小布局按目标形状重复铺开, 可以保留独立的缓冲槽轴"
  },
  "knowledge_points": [
    "tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage",
    "cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B"
  ],
  "prerequisites": [
    "cute.arch.layout_k_sw128",
    "cutlass.numeric.half_t",
    "cute.tensor.underscore",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    using Atom = GMMA::Layout_K_SW128_Atom<H>;
    auto a = tile_to_shape(Atom{}, make_shape(_128{}, _64{}, _2{}));
    auto b = tile_to_shape(Atom{}, make_shape(_64{}, _64{}, _2{}));
    constexpr int tx = (size(a(_, _, 0)) + size(b(_, _, 0))) * sizeof(H);
    static_assert(tx == 24576);
    static_assert((cosize(a) + cosize(b)) * sizeof(H) == 2 * tx);
}
