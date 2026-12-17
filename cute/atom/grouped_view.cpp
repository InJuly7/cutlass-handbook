/* demo-meta
{
  "id": "cute.atom.grouped_view",
  "learned": false,
  "title": "组合 · 合并源视图的两个重复轴",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "一个线程有 4 个基本输出位置, 沿 M 和 N 各重复两次. 合并后可以按一个下标遍历四组, 每次只清除一组."
  ],
  "prerequisites": [
    "cute.atom.retile_s",
    "cute.tensor.group_modes",
    "cute.tensor.underscore"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    using H = cutlass::half_t;
    auto plan = make_tiled_copy_C(Copy_Atom<UniversalCopy<int>, H>{}, mma);
    auto c = make_tensor<H>(make_shape(_32{}, _16{}));
    auto regs = mma.get_slice(0).partition_fragment_C(c);
    fill(regs, H(1));
    auto src = plan.get_slice(0).retile_S(regs);
    auto groups = group_modes<1, 3>(src);
    static_assert(size<0>(groups) == 4 && size<1>(groups) == 4);
    clear(groups(_, 2));
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
            assert(float(src(i, j % 2, j / 2)) == (j == 2 ? 0.f : 1.f));
}
