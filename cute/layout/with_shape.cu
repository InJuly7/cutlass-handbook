/* demo-meta
{
  "id": "cute.layout.with_shape",
  "learned": false,
  "title": "Layout::with_shape - 按线性坐标重新解释布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout::with_shape": "按线性坐标重新解释布局"
  },
  "knowledge_points": [
    "把长度 6, 步长 2 的布局重解释为 2x3. 新 shape 的线性坐标 i 对应相同偏移 2i."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.make_layout",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto old_layout = make_layout(_6{}, _2{});
    constexpr auto reshaped = old_layout.with_shape(Shape<_2,_3>{});
    static_assert(rank(reshaped) == 2);
    for (int i=0; i<6; ++i) assert(old_layout(i) == reshaped(i));
    assert(reshaped(1,2) == 10);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
