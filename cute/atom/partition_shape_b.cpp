/* demo-meta
{
  "id": "cute.atom.partition_shape_b",
  "learned": false,
  "title": "partition_shape_B · 按 MMA 计划推导 B 的分片形状",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "partition_shape_B": "输入逻辑形状, 保留额外模式并返回线程分片形状."
  },
  "knowledge_points": [
    "对带两个附加槽的 B 视图, 逐个核对一个 warp 各线程实际分片与预计算结果."
  ],
  "prerequisites": [
    "cute.atom.partition_b",
    "cute.tensor.make_tensor",
    "cute.layout.shape_of",
    "cute.atom.partition_shape_a"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;
int main() {
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    auto mma = make_tiled_mma(Atom{});
    auto dims = make_shape(_8{}, _32{}, _2{});
    auto expected = partition_shape_B(mma, dims);
    static_assert(size(expected) == 16);
    auto tensor = make_tensor<cutlass::half_t>(dims);
    for (int lane = 0; lane < 32; ++lane)
        assert(shape(mma.get_slice(lane).partition_B(tensor)) == expected);
}
