/* demo-meta
{
  "id": "cute.atom.partition_fragment_a",
  "learned": false,
  "title": "partition_fragment_A · 左输入的私有片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "partition_fragment_A": "为线程分配 A 的输入片段"
  },
  "knowledge_points": [
    "一个 warp 分摊 16×16 个半精度输入, 单线程有 8 个元素."
  ],
  "prerequisites": [
    "cute.atom.partition_c"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    auto a = make_tensor<cutlass::half_t>(make_shape(_16{}, _16{}));
    auto regs = mma.get_slice(0).partition_fragment_A(a);
    static_assert(size(regs) == 8);
}
