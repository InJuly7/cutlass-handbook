/* demo-meta
{
  "id": "cute.layout.make_stride",
  "learned": true,
  "title": "make_stride - 沿每个轴走一步有多远",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_stride": "把各轴前进一步时的偏移增量组成步长元组"
  },
  "knowledge_points": [
    "(5,1) 表示下一行加 5, 下一列加 1. 步长不决定有几行几列."
  ],
  "prerequisites": [
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto step = make_stride(_5{}, _1{});
    static_assert(get<0>(step) == 5);
    static_assert(get<1>(step) == 1);
    static_assert(2 * get<0>(step) + 3 * get<1>(step) == 13);
    // blockDim.x = 32
    int pitch = blockDim.x + 1;
    auto dynamic = make_stride(pitch, 1);
    assert(get<0>(dynamic) * 2 + get<1>(dynamic) == 67);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
