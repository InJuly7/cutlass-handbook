/* demo-meta
{
  "id": "cute.atom.mma_traits_valtypec",
  "learned": false,
  "title": "MMA_Traits::ValTypeC - 累加值 C的元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::ValTypeC": "乘加指令 traits 中声明的累加值 C类型."
  },
  "knowledge_points": [
    "FP16 输入, FP32 累加的指令中, 累加值 C是 float."
  ],
  "prerequisites": [
    "cute.atom.mma_traits"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32F16F16F32_TN>;
    using Element = MMA_Traits::ValTypeC;
    static_assert(std::is_same_v<Element, float>);
    Element value = float(threadIdx.x);
    assert(value == float(threadIdx.x));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
