/* demo-meta
{
  "id": "cute.atom.make_tiled_copy",
  "learned": false,
  "title": "make_tiled_copy · 把线程布局和值布局组合为复制计划",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy": "组合复制原子、线程布局和值布局"
  },
  "knowledge_points": [
    "4 个线程各负责 2 个值. size(plan) 得到线程数 4, 不会发起搬运.",
    "用二维线程布局 (8,4) 配合值布局 (1,8). 每个线程沿第二轴取 8 个连续 half, 总线程数仍为 32."
  ],
  "prerequisites": [
    "cute.atom.copy_atom",
    "cute.layout.size",
    "cute.tensor.uint128"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    {
        auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                    make_layout(_4{}), make_layout(_2{}));
        static_assert(size(plan) == 4);
    }
    {
        using H = cutlass::half_t;
        using Op = Copy_Atom<UniversalCopy<cute::uint128_t>, H>;
        auto threads = make_layout(make_shape(_8{}, _4{}), make_stride(_4{}, _1{}));
        auto values = make_layout(make_shape(_1{}, _8{}));
        auto plan = make_tiled_copy(Op{}, threads, values);
        static_assert(size(plan) == 32 && Op::NumValSrc == 8);
    }
}
