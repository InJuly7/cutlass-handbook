/* demo-meta
{
  "id": "cute.atom.make_tiled_copy_a",
  "learned": false,
  "title": "make_tiled_copy_A - 由乘加分工推导左输入加载计划",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy_A": "根据乘加的 A 操作数推导搬运布局"
  },
  "knowledge_points": [
    "复制计划和乘加计划使用相同的 32 个线程.",
    "每个实际 lane 取得一个左输入源视图, 核对覆盖范围与乘加的左输入片段等大."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.ldsm",
    "cute.atom.copy_atom",
    "cute.atom.partition_s",
    "cute.atom.partition_a",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    using Load = Copy_Atom<SM75_U32x4_LDSM_N, cutlass::half_t>;
    auto plan = make_tiled_copy_A(Load{}, mma);
    static_assert(size(plan) == size(mma));
    int lane = threadIdx.x;
    auto coords = make_identity_tensor(make_shape(_16{}, _16{}));
    auto src = plan.get_slice(lane).partition_S(coords);
    auto fragment = mma.get_slice(lane).partition_A(coords);
    static_assert(size(src) == size(fragment));
    assert(get<0>(src(0)) < 16 && get<1>(src(0)) < 16);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
