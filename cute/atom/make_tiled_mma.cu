/* demo-meta
{
  "id": "cute.atom.make_tiled_mma",
  "learned": false,
  "title": "make_tiled_mma - 从单个原子构造乘加计划",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_mma": "将基本单元组织为线程协作的乘加布局"
  },
  "knowledge_points": [
    "默认布局占用一个 warp, 即 32 个线程.",
    "第二个参数指定原子的线程布局, 第三个参数描述各轴覆盖. 这里扩大 N 轴覆盖, 线程数仍为 32.",
    "在 GPU 上创建计划, 核对实际 warp 的线程数."
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.tensor.tile"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
        static_assert(size(mma) == 32);
        assert(size(mma) == blockDim.x);
    }
    {
        using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
        auto warps = make_layout(make_shape(_1{}, _1{}, _1{}));
        auto mma = make_tiled_mma(Atom{}, warps, cute::Tile<_16, _16, _16>{});
        static_assert(size(mma) == 32);
        assert(size(mma) == blockDim.x);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
