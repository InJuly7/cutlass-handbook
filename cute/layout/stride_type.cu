/* demo-meta
{
  "id": "cute.layout.stride_type",
  "learned": false,
  "title": "Stride - 显式写出步长类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Stride": "在类型中固定部分轴的步长, 其余轴可在运行时给出."
  },
  "knowledge_points": [
    "第二轴步长恒为 1, 第一轴步长为运行时整数 lane+1."
  ],
  "prerequisites": [
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

__global__ void probe() {
    using S = cute::Stride<int, cute::_1>;
    auto step = cute::make_stride(int(threadIdx.x) + 1, cute::_1{});
    static_assert(std::is_same_v<S, decltype(step)>);
    assert(cute::get<0>(step) == int(threadIdx.x) + 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
