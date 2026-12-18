/* demo-meta
{
  "id": "cute.atom.retile_d",
  "learned": false,
  "title": "retile_D - 重排片段视图",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "retile_D": "按复制目标的索引方式查看同一片段"
  },
  "knowledge_points": [
    "用目标视图写入第一个元素, 原片段随之变化. 两个视图都有 8 个元素.",
    "B 也能用 retile_D 获得复制目标. 源矩阵不变, 通过目标写入的数据只进入私有片段."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_a",
    "cute.atom.make_tiled_copy_a",
    "cute.atom.partition_fragment_b",
    "cute.atom.make_tiled_copy_b"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        using H = cutlass::half_t;
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
        auto load = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, H>{}, mma);
        H data[256]{};
        auto a = make_tensor(data + 0, make_shape(_16{}, _16{}));
        auto regs = mma.get_slice(0).partition_fragment_A(a);
        auto dst = load.get_slice(0).retile_D(regs);
        static_assert(size(dst) == 8 && size(regs) == 8);
        dst(0) = H(3);
        assert(float(regs(0)) == 3);
    }
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

        using H = cutlass::half_t;
        auto plan = make_tiled_copy_B(Copy_Atom<UniversalCopy<int>, H>{}, mma);
        auto b = make_tensor<H>(make_shape(_8{}, _16{}));
        fill(b, H(2));
        auto regs = mma.get_slice(0).partition_fragment_B(b);
        auto dst = plan.get_slice(0).retile_D(regs);
        static_assert(size(dst) == 4);
        fill(dst, H(6));
        for (int i = 0; i < 4; ++i) assert(float(regs(i)) == 6);
        assert(float(b(0)) == 2);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
