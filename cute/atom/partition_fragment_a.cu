/* demo-meta
{
  "id": "cute.atom.partition_fragment_a",
  "learned": false,
  "title": "partition_fragment_A - 左输入的私有片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_fragment_A": "为线程分配 A 的输入片段"
  },
  "knowledge_points": [
    "一个 warp 分摊 16x16 个半精度输入, 单线程有 8 个元素.",
    "用 partition_A 访问原值, 用 partition_fragment_A 暂存. 修改片段不会改变原视图."
  ],
  "prerequisites": [
    "cute.atom.partition_c",
    "cute.atom.partition_a",
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

        auto a = make_tensor<cutlass::half_t>(make_shape(_16{}, _16{}));
        auto regs = mma.get_slice(0).partition_fragment_A(a);
        static_assert(size(regs) == 8);
    }
    {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

        using H = cutlass::half_t;
        auto a = make_tensor<H>(make_shape(_16{}, _16{}));
        fill(a, H(2));
        auto thread = mma.get_slice(0);
        auto view = thread.partition_A(a);
        auto frag = thread.partition_fragment_A(a);
        copy(view, frag);
        assert(float(frag(0)) == 2);
        frag(0) = H(7);
        assert(float(view(0)) == 2);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
