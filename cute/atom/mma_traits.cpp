/* demo-meta
{
  "id": "cute.atom.mma_traits",
  "learned": false,
  "title": "MMA_Traits · 从操作类型读取矩阵形状",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits": "描述乘加指令的形状和分工"
  },
  "knowledge_points": [
    "Shape_MNK 给出 16 行、8 列和长度 16 的归约轴."
  ],
  "prerequisites": [
    "cute.atom.sm80_mma",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Traits = MMA_Traits<SM80_16x8x16_F16F16F16F16_TN>;
    constexpr auto dims = Traits::Shape_MNK{};
    static_assert(size<0>(dims) == 16);
    static_assert(size<1>(dims) == 8);
    static_assert(size<2>(dims) == 16);
}
