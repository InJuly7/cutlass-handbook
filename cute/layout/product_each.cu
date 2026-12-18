/* demo-meta
{
  "id": "cute.layout.product_each",
  "learned": false,
  "title": "cute::product_each - 把嵌套形状每个顶层轴压成长度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::product_each": "分别求每个顶层轴的叶子乘积, 保留顶层轴数."
  },
  "knowledge_points": [
    "嵌套形状 ((2,3),(4,5)) 的各顶层模式分别包含 6 和 20 个位置, 返回形状 (6,20)."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    constexpr auto a = cute::make_shape(cute::_2{}, cute::_3{});
    constexpr auto b = cute::make_shape(cute::_4{}, cute::_5{});
    constexpr auto extent = cute::make_shape(a, b);
    constexpr auto totals = cute::product_each(extent);
    static_assert(totals == cute::make_shape(cute::_6{}, cute::Int<20>{}));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
