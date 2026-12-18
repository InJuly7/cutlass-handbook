/* demo-meta
{
  "id": "cute.atom.mma_traits_val_type_b",
  "learned": false,
  "title": "MMA_Traits::ValTypeB - 读取操作 B 的逻辑元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::ValTypeB": "读取乘法操作的 B 元素类型."
  },
  "knowledge_points": [
    "比较 FP16 与 BF16 操作, B 类型分别是 half_t 与 bfloat16_t."
  ],
  "prerequisites": [
    "cute.atom.mma_traits_val_type_a"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    {
        using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32F16F16F32_TN>;
        static_assert(std::is_same_v<MMA_Traits::ValTypeB, cutlass::half_t>);
    }
    {
        using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32BF16BF16F32_TN>;
        static_assert(std::is_same_v<MMA_Traits::ValTypeB, cutlass::bfloat16_t>);
    }
}
