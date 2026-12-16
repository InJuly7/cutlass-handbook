/* demo-meta
{
  "id": "cute.atom.make_tiled_copy_c",
  "learned": false,
  "title": "make_tiled_copy_C · 从输出反推写回分工",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy_C": "按乘加输出的线程和值布局建立复制计划, 使复制目标与输出坐标一致."
  },
  "knowledge_points": [
    "一次 32 位访问覆盖两个 half. 每个线程有 4 个输出, 对应两次访问."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_c",
    "cute.atom.copy_atom",
    "cute.atom.partition_d"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    using H = cutlass::half_t;
    using Store = Copy_Atom<UniversalCopy<int>, H>;
    auto plan = make_tiled_copy_C(Store{}, mma);
    auto c = make_tensor<H>(make_shape(_16{}, _8{}));
    auto dst = plan.get_slice(0).partition_D(c);
    static_assert(size(plan) == 32 && size(dst) == 4);
    static_assert(size(dst) / Store::NumValDst == 2);
}
