/* demo-meta
{
  "id": "cute.atom.mma_traits",
  "learned": false,
  "title": "MMA_Traits - 乘加操作的 traits 类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits": "描述乘加指令的形状和分工"
  },
  "knowledge_points": [
    "用操作类型实例化对应的 traits, traits 是可默认构造的类型. 下一课读取其 Shape_MNK."
  ],
  "prerequisites": [
    "cute.atom.sm80_mma",
    "cute.layout.size"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Traits = MMA_Traits<SM80_16x8x16_F16F16F16F16_TN>;
    static_assert(std::is_default_constructible_v<Traits>);
}
