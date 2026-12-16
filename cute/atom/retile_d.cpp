/* demo-meta
{
  "id": "cute.atom.retile_d",
  "learned": false,
  "title": "make_tiled_copy_A / partition_fragment_A / retile_D · 重排片段视图",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "make_tiled_copy_A": "根据乘加的 A 操作数推导搬运布局",
    "partition_fragment_A": "为线程分配 A 的输入片段",
    "retile_D": "按复制目标的索引方式查看同一片段"
  },
  "knowledge_points": [
    "make_tiled_copy_A 从 MMA 反推加载分工",
    "retile_D 只改变索引方式, 不发起共享内存加载"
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
