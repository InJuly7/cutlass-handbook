/* demo-meta
{
  "id": "cute.util.gcd",
  "learned": false,
  "title": "cute::gcd · 计算公约数选择共用分块粒度",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::gcd": "计算公约数选择共用分块粒度"
  },
  "knowledge_points": [
    "96 和 64 的最大公约数为 32。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/numeric/math.hpp>
__global__ void probe() {
    static_assert(cute::gcd(96, 64) == 32);
    int multiple = int(threadIdx.x) + 1;
    assert(cute::gcd(6 * multiple, 4 * multiple) == 2 * multiple);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
