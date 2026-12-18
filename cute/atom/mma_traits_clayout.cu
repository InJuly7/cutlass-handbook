/* demo-meta
{
  "id": "cute.atom.mma_traits_clayout",
  "learned": false,
  "title": "MMA_Traits::CLayout - 线程与C元素的映射",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MMA_Traits::CLayout": "将逻辑线程编号与线程内累加值编号映射到 C 的 (M,N) 线性坐标."
  },
  "knowledge_points": [
    "32 个线程每线程 4 项, 总计 128 个元素; 每个线程与值编号组合都映射到合法偏移."
  ],
  "prerequisites": [
    "cute.atom.mma_traits",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using MMA_Traits = cute::MMA_Traits<SM80_16x8x16_F32F16F16F32_TN>;
    constexpr auto map = MMA_Traits::CLayout{};
    static_assert(size<0>(map) == 32 && size<1>(map) == 4);
    int lane = threadIdx.x;
    for (int v = 0; v < 4; ++v) {
        int pos = map(lane, v);
        assert(pos == 32 * (lane % 4) + lane / 4 + 16 * (v % 2) + 8 * (v / 2));
        assert(pos >= 0 && pos < 128);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
