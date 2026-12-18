/* demo-meta
{
  "id": "cute.layout.max",
  "learned": false,
  "title": "max · 比较两段空间需求",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "max": "返回两个算术值中较大的值."
  },
  "knowledge_points": [
    "两段数据分时复用同一块存储时要容纳较大者. 同时存活的两份数据仍需相加."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr int first = 12 + 8;
    constexpr int second = 16;
    static_assert(cute::max(first, second) == 20);
    static_assert(cute::max(first, 24) == 24);
    int lane = threadIdx.x;
    assert(cute::max(lane, 15) == (lane > 15 ? lane : 15));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
