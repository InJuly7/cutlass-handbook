/* demo-meta
{
  "id": "cute.atom.make_tiled_copy_b",
  "learned": false,
  "title": "make_tiled_copy_B - 从 B 反推加载分工",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy_B": "按乘加右输入的线程和值布局建立复制计划. B 的第一个轴是 N."
  },
  "knowledge_points": [
    "单个 warp 的 8x16 右输入对应 32 个线程. 每线程的复制目标与 B 片段同为 4 个值.",
    "N 的覆盖扩至 16 时, 每线程有 8 个 half, 恰好匹配一次 SM75_U32x4_LDSM_N 的目标宽度. 这里只核对布局, 不执行加载.",
    "实际 lane 取得目标视图, 通过该视图写入并验证设备端可访问."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_b",
    "cute.atom.copy_atom",
    "cute.atom.partition_d",
    "cute.atom.ldsm",
    "cute.atom.tile_size",
    "cute.atom.copy_atom_num_val_dst"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

        using H = cutlass::half_t;
        using Load = Copy_Atom<UniversalCopy<int>, H>;
        auto plan = make_tiled_copy_B(Load{}, mma);
        static_assert(size(plan) == 32);
        auto b = make_tensor<H>(make_shape(_8{}, _16{}));
        auto dst = plan.get_slice(threadIdx.x).partition_D(b);
        auto frag = mma.get_slice(threadIdx.x).partition_fragment_B(b);
        static_assert(size(dst) == 4 && size(dst) == size(frag));
    }
    {
        using H = cutlass::half_t;
        using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
        auto warps = make_layout(make_shape(_1{}, _1{}, _1{}));
        auto mma = make_tiled_mma(Atom{}, warps, cute::Tile<_16, _16, _16>{});
        using Load = Copy_Atom<Copy_Traits<SM75_U32x4_LDSM_N>, H>;
        auto plan = make_tiled_copy_B(Load{}, mma);
        auto b = make_tensor<H>(make_shape(_16{}, _16{}));
        auto dst = plan.get_slice(threadIdx.x).partition_D(b);
        auto frag = mma.get_slice(threadIdx.x).partition_fragment_B(b);
        static_assert(size(plan) == 32 && tile_size<1>(mma) == 16);
        static_assert(Load::NumValDst == 8 && size(dst) == 8);
        static_assert(size(frag) == size(dst));
        dst(0) = H(float(threadIdx.x));
        assert(float(dst(0)) == float(threadIdx.x));
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
