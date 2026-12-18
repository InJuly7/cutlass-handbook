/* demo-meta
{
  "id": "cute.tensor.make_ordered_layout",
  "learned": false,
  "title": "make_ordered_layout - 指定各轴紧凑排列的优先级",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_ordered_layout": "顺序元组中 0 所在的轴最先变化, 后续轴依次乘上前面各轴的长度."
  },
  "knowledge_points": [
    "对 (2,3,4) 使用顺序 (1,0,2), 第 1 轴连续, 步长为 (3,1,6)."
  ],
  "prerequisites": [
    "cute.tensor.step",
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto dims = make_shape(_2{}, _3{}, _4{});
    constexpr auto grid = make_ordered_layout(dims, Step<_1, _0, _2>{});
    static_assert(stride<0>(grid) == 3);
    static_assert(stride<1>(grid) == 1);
    static_assert(stride<2>(grid) == 6);
    static_assert(grid(1, 2, 3) == 23);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
