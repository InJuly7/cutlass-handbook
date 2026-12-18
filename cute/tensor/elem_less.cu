/* demo-meta
{
  "id": "cute.tensor.elem_less",
  "learned": false,
  "title": "elem_less · 逐轴判断是否在边界内",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "elem_less": "对两个等结构的坐标逐项做严格小于比较, 每轴都要满足."
  },
  "knowledge_points": [
    "对形状 (3,5), (2,4) 有效, (2,5) 和 (3,0) 越过边界."
  ],
  "prerequisites": [
    "cute.tensor.make_coord",
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto dims = make_shape(3, 5);
    static_assert(elem_less(make_coord(2, 4), dims));
    static_assert(!elem_less(make_coord(2, 5), dims));
    static_assert(!elem_less(make_coord(3, 0), dims));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
