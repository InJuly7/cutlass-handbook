/* demo-meta
{
  "id": "cute.atom.mma_traits_shape_mnk",
  "learned": false,
  "title": "MMA_Traits::Shape_MNK - 读取乘加的 M, N, K",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::Shape_MNK": "操作覆盖的逻辑形状."
  },
  "knowledge_points": [
    "16x8x16 的三个模式分别是 M, N, K."
  ],
  "prerequisites": [
    "cute.atom.mma_traits",
    "cute.layout.size"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F16F16F16F16_TN>;
    constexpr auto dims = MMA_Traits::Shape_MNK{};
    static_assert(size<0>(dims) == 16);
    static_assert(size<1>(dims) == 8);
    static_assert(size<2>(dims) == 16);
}
