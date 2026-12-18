/* demo-meta
{
  "id": "cutlass.numeric.round_up",
  "learned": false,
  "title": "cutlass::round_up - 将数量向上对齐到倍数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::round_up": "将数量向上对齐到倍数"
  },
  "knowledge_points": [
    "13 向上对齐到 4 的倍数为 16, 16 保持不变."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
__global__ void probe() {
    assert(cutlass::round_up(13, 4) == 16);
    assert(cutlass::round_up(16, 4) == 16);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
