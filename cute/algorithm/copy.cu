/* demo-meta
{
  "id": "cute.algorithm.copy",
  "learned": false,
  "title": "copy · 分配片段与复制数据",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "copy": "把源张量的元素写入目标张量"
  },
  "knowledge_points": [
    "copy 之后清空源, 目标仍为 5. 这和指针视图共享写入的行为不同."
  ],
  "prerequisites": [
    "cute.algorithm.clear",
    "cute.algorithm.make_fragment_like"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto x = make_tensor<int>(make_shape(_3{}));
    fill(x, 5);
    auto y = make_fragment_like(x);
    copy(x, y);
    clear(x);
    for (int i = 0; i < 3; ++i) assert(y(i) == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
