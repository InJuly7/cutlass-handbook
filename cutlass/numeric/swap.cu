/* demo-meta
{
  "id": "cutlass.numeric.swap",
  "learned": false,
  "title": "cutlass::swap · 交换两个标量值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::swap": "交换两个标量值"
  },
  "knowledge_points": [
    "两个值经交换后各自等于对方的初值。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
__global__ void probe() {
    int a = 3, b = 7;
    cutlass::swap(a, b);
    assert(a == 7 && b == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
