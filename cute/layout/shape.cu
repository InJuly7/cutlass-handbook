/* demo-meta
{
  "id": "cute.layout.shape",
  "learned": false,
  "title": "Shape - 显式写出形状类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Shape": "指定各轴类型的元组. make_shape 根据参数推导同一种类型."
  },
  "knowledge_points": [
    "前一轴是静态长度 3, 后一轴随 lane 编号变化, 类型仍为 int."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

__global__ void probe() {
    using S = cute::Shape<cute::_3, int>;
    auto shape = cute::make_shape(cute::_3{}, int(threadIdx.x) + 1);
    static_assert(std::is_same_v<S, decltype(shape)>);
    assert(cute::get<1>(shape) == int(threadIdx.x) + 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
