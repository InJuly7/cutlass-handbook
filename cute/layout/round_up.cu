/* demo-meta
{
  "id": "cute.layout.round_up",
  "learned": false,
  "title": "round_up · 补齐到指定倍数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "round_up": "返回不小于给定长度的最小对齐倍数."
  },
  "knowledge_points": [
    "17 向上对齐到 8 的倍数得到 24. 先求块数再乘块长得到相同结果."
  ],
  "prerequisites": [
    "cute.layout.ceil_div"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    static_assert(round_up(17, 8) == 24);
    static_assert(round_up(16, 8) == 16);
    static_assert(round_up(17, 8) == cute::ceil_div(17, 8) * 8);
    int count = threadIdx.x + 1;
    assert(round_up(count, 8) == ((count + 7) / 8) * 8);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
