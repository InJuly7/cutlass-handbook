/* demo-meta
{
  "id": "cute.util.abs",
  "learned": false,
  "title": "cute::abs - 取得标量的绝对值",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::abs": "取得标量的绝对值"
  },
  "knowledge_points": [
    "负数变为正数, 非负值保持不变."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/numeric/math.hpp>
__global__ void probe() {
    static_assert(cute::abs(-3) == 3);
    static_assert(cute::abs(4u) == 4u);
    int value = int(threadIdx.x) - 16;
    assert(cute::abs(value) == (value < 0 ? -value : value));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
