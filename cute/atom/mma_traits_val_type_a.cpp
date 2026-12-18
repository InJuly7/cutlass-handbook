/* demo-meta
{
  "id": "cute.atom.mma_traits_val_type_a",
  "learned": false,
  "title": "MMA_Traits::ValTypeA · 读取操作 A 的逻辑元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::ValTypeA": "读取操作 A 的逻辑元素类型"
  },
  "knowledge_points": [
    "FP16 和 BF16 乘加的 traits 分别返回相应的 A 元素类型。"
  ],
  "prerequisites": [
    "cute.atom.mma_traits",
    "cutlass.numeric.half_t",
    "cutlass.numeric.bf16"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
using namespace cute;
int main() {
    {
        using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32F16F16F32_TN>;
        static_assert(std::is_same_v<MMA_Traits::ValTypeA, cutlass::half_t>);
    }
    {
        using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32BF16BF16F32_TN>;
        static_assert(std::is_same_v<MMA_Traits::ValTypeA, cutlass::bfloat16_t>);
    }
}
