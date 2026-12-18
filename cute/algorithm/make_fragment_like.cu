/* demo-meta
{
  "id": "cute.algorithm.make_fragment_like",
  "learned": false,
  "title": "make_fragment_like · 创建独立片段",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_fragment_like": "按输入张量的形状和元素类型创建独立片段, 不自动复制值"
  },
  "knowledge_points": [
    "形状相同, 存储独立. 新片段不会自动复制原值."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto x = make_tensor<int>(make_shape(_2{}, _3{}));
    auto y = make_fragment_like(x);
    static_assert(size<0>(y) == 2 && size<1>(y) == 3);
    x(0) = 1;
    y(0) = 2;
    assert(x(0) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
