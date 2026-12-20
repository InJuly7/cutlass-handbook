/* demo-meta
{
  "id": "cute.layout.make_shape",
  "learned": true,
  "title": "make_shape - 按轴排列长度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_shape": "把各轴长度按给定次序组成形状, 不分配元素"
  },
  "knowledge_points": [
    "静态长度可以用 _3{} 表示, 动态长度可以用 int 表示. 交换轴顺序会改变形状."
  ],
  "prerequisites": [
    "cute.layout.int"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    // using _3 = Int<3>;
    constexpr auto shape = make_shape(_3{}, _4{});
    static_assert(shape == make_shape(3, 4));
    int rows = 3;
    assert(shape == make_shape(rows, 4));
    assert(shape != make_shape(4, rows));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
