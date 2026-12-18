/* demo-meta
{
  "id": "cute.algorithm.clear",
  "learned": false,
  "title": "clear - 将所有位置清零",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "clear": "将每个元素清零"
  },
  "knowledge_points": [
    "先写入 7, 再清零, 三个位置都变为 0."
  ],
  "prerequisites": [
    "cute.algorithm.fill"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto x = make_tensor<int>(make_shape(_3{}));
    fill(x, 7);
    for (int i = 0; i < 3; ++i) assert(x(i) == 7);
    clear(x);
    for (int i = 0; i < 3; ++i) assert(x(i) == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
