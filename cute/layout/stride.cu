/* demo-meta
{
  "id": "cute.layout.stride",
  "learned": false,
  "title": "stride · 读取某一轴的步长",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "stride": "读取指定轴的步长"
  },
  "knowledge_points": [
    "stride<0> 对应行步长, stride<1> 对应列步长."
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
    constexpr auto layout = make_layout(make_shape(3, 4), make_stride(5, 1));
    static_assert(stride<0>(layout) == 5);
    static_assert(stride<1>(layout) == 1);
    auto dynamic = make_layout(make_shape(4, 8), make_stride(int(blockDim.x), 1));
    assert(stride<0>(dynamic) == 32 && stride<1>(dynamic) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
