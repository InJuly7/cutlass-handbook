/* demo-meta
{
  "id": "cute.atom.mma_traits_thrid",
  "learned": false,
  "title": "MMA_Traits::ThrID - 原子逻辑线程到物理线程",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::ThrID": "乘加指令 traits 中的线程编号映射."
  },
  "knowledge_points": [
    "该 SM80 原子使用一个 warp, 32 个逻辑线程分别映射到同编号的实际 lane."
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
    constexpr auto map = MMA_Traits::ThrID{};
    assert(map(threadIdx.x) == threadIdx.x);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
