/* demo-meta
{
  "id": "cute.layout.get",
  "learned": false,
  "title": "get - 按下标取一项",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get": "按从 0 开始的模板下标取出一项"
  },
  "knowledge_points": [
    "下标从 0 开始. 多个模板下标可逐层访问嵌套项."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto shape = make_shape(make_shape(2, 3), 4);
    static_assert(get<1>(shape) == 4);
    static_assert(get<0, 1>(shape) == 3);
    auto coord = make_shape(make_shape(2, int(threadIdx.x)), 4);
    assert((get<0, 1>(coord) == int(threadIdx.x)));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
