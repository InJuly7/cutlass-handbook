/* demo-meta
{
  "id": "cute.arch.tile_to_shape",
  "learned": false,
  "title": "tile_to_shape - 扩展布局到指定形状",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tile_to_shape": "将小布局按目标形状重复铺开, 可以保留独立的缓冲槽轴"
  },
  "knowledge_points": [
    "tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage",
    "cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B",
    "扩展带 Swizzle 的布局时, 先扩展内层布局, 再对完整偏移做重排. 8x32 的第二个块从偏移 256 开始, 其首个逻辑元素映到 288."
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

__global__ void probe() {
    {
        using H = cutlass::half_t;
        using Atom = GMMA::Layout_K_SW128_Atom<H>;
        auto a = tile_to_shape(Atom{}, make_shape(_128{}, _64{}, _2{}));
        auto b = tile_to_shape(Atom{}, make_shape(_64{}, _64{}, _2{}));
        constexpr int tx = (size(a(_, _, 0)) + size(b(_, _, 0))) * sizeof(H);
        static_assert(tx == 24576);
        static_assert((cosize(a) + cosize(b)) * sizeof(H) == 2 * tx);
    }
    {
        auto block = make_layout(make_shape(_8{}, _32{}), GenRowMajor{});
        auto reorder = Swizzle<3, 3, 3>{};
        auto shape = make_shape(_16{}, _32{});
        auto expanded = tile_to_shape(composition(reorder, block), shape);
        auto plain = tile_to_shape(block, shape);
        static_assert(plain(8, 0) == 256);
        static_assert(expanded(8, 0) == 288);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 32; ++j)
                assert(expanded(i, j) == reorder(plain(i, j)));
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
