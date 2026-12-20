/* demo-meta
{
  "id": "cute.layout.size",
  "learned": true,
  "title": "size - 有多少个逻辑位置",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "size": "返回形状或布局的逻辑元素数, 指定模板下标时只计算该轴"
  },
  "knowledge_points": [
    "size<0> 和 size<1> 分别为 3 和 4. size 是两者的乘积 12, 不把行间空位算进去."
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
    constexpr auto shape = make_shape(_3{}, _4{});
    // layout (3, 4):(5, 1)
    constexpr auto layout = make_layout(shape, make_stride(_5{}, _1{}));
    static_assert(size<0>(layout) == 3);
    static_assert(size<1>(layout) == 4);
    static_assert(size<0>(layout) == get<0>(shape) && size<1>(layout) == get<1>(shape));
    // size(layout) == size<0>(layout) * size<1>(layout)
    // size(layout) == get<0>(shape) * get<1>(shape)
    static_assert(size(layout) == size(shape));
    static_assert(size(layout) == 12);
    // blockDim.x = 32
    auto dynamic = make_layout(make_shape(int(blockDim.x), 3));
    assert(size(dynamic) == 96);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
