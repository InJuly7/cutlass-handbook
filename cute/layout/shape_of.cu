/* demo-meta
{
  "id": "cute.layout.shape_of",
  "learned": false,
  "title": "cute::shape · 从布局取回形状",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::shape": "读取布局各轴的长度或指定子轴的形状, 不把步长算进长度."
  },
  "knowledge_points": [
    "步长 (8,1) 不改变 (3,4) 的逻辑范围."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto grid = make_layout(make_shape(3, 4), make_stride(8, 1));
    static_assert(cute::shape(grid) == make_shape(3, 4));
    static_assert(cute::shape<1>(grid) == 4);
    auto dynamic = make_layout(make_shape(int(blockDim.x), 4));
    assert(cute::shape<0>(dynamic) == 32);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
