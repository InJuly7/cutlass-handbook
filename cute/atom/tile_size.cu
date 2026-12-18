/* demo-meta
{
  "id": "cute.atom.tile_size",
  "learned": false,
  "title": "tile_size - 读取三个轴的覆盖范围",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tile_size": "读取乘加布局在指定轴上覆盖的元素数"
  },
  "knowledge_points": [
    "一个 warp 覆盖 16x8 的输出和长度 16 的归约轴.",
    "同样的 32 个线程, 显式设置 N 的覆盖为 16 后 tile_size<1> 从 8 变为 16.",
    "用 2x2 个 warp 对比两个参数. 线程布局把参与线程数增加到 128, 再把 N 的覆盖从 16 扩到 32, 线程数保持不变. 第三组只检查布局类型, 不发起多 warp 计算.",
    "一个实际 warp 的计划宽度与线程块宽度匹配."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

        static_assert(tile_size<0>(mma) == 16);
        static_assert(tile_size<1>(mma) == 8);
        static_assert(tile_size<2>(mma) == 16);
        assert(size(mma) == blockDim.x);
    }
    {
        using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
        auto warps = make_layout(make_shape(_1{}, _1{}, _1{}));
        auto mma = make_tiled_mma(Atom{}, warps, cute::Tile<_16, _16, _16>{});
        static_assert(size(mma) == 32 && tile_size<1>(mma) == 16);
    }
    {
        using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
        auto warps = make_layout(make_shape(_2{}, _2{}, _1{}));
        auto base = make_tiled_mma(Atom{}, warps);
        auto wide = make_tiled_mma(Atom{}, warps, cute::Tile<_32, _32, _16>{});
        static_assert(size(base) == 4 * 32 && size(wide) == size(base));
        static_assert(tile_size<0>(base) == 32 && tile_size<0>(wide) == 32);
        static_assert(tile_size<1>(base) == 16 && tile_size<1>(wide) == 32);
        static_assert(tile_size<2>(base) == 16 && tile_size<2>(wide) == 16);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
