/* demo-meta
{
  "id": "cutlass.numeric.ceil_div",
  "learned": false,
  "title": "cutlass::ceil_div - 向上取整计算 tile 数量",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::ceil_div": "向上取整计算 tile 数量"
  },
  "knowledge_points": [
    "13 个元素每块 4 个需要 4 块, 16 个元素也需要 4 块."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
__global__ void probe() {
    assert(cutlass::ceil_div(13, 4) == 4);
    assert(cutlass::ceil_div(16, 4) == 4);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
