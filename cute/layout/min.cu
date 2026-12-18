/* demo-meta
{
  "id": "cute.layout.min",
  "learned": false,
  "title": "min · 限制预览范围",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "min": "返回两个算术值中较小的值."
  },
  "knowledge_points": [
    "上限设为 8, 长度 3 保留 3, 长度 12 截为 8."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    static_assert(cute::min(8, 3) == 3);
    static_assert(cute::min(8, 12) == 8);
    int lane = threadIdx.x;
    assert(cute::min(lane, 15) == (lane < 15 ? lane : 15));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
