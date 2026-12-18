/* demo-meta
{
  "id": "cutlass.numeric.half_t",
  "learned": false,
  "title": "half_t - 半精度数值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "half_t": "表示一个半精度浮点数"
  },
  "knowledge_points": [
    "一个 half_t 占 2 字节. 1.5 可以精确往返转换."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    cutlass::half_t h(1.5f);
    static_assert(sizeof(h) == 2);
    assert(float(h) == 1.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
