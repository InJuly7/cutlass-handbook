/* demo-meta
{
  "id": "cute.layout.underscore",
  "learned": false,
  "title": "cute::Underscore - 切片时保留一个维度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::Underscore": "用 Underscore 类型占位, 表示保留整个坐标轴."
  },
  "knowledge_points": [
    "对 2x3 布局选择不同的固定坐标, 依次保留长度为 2 和 3 的轴."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.make_shape",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    auto grid = cute::make_layout(cute::make_shape(cute::_2{}, cute::_3{}));
    auto column = grid(cute::Underscore{}, cute::_1{});
    auto row = grid(cute::_1{}, cute::Underscore{});
    static_assert(cute::size(column) == 2);
    static_assert(cute::size(row) == 3);
    int lane = threadIdx.x;
    assert(column(lane % 2) == lane % 2);
    assert(row(lane % 3) == 2 * (lane % 3));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
