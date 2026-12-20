/* demo-meta
{
  "id": "cute.layout.make_layout",
  "learned": true,
  "title": "make_layout - 坐标如何变成偏移",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_layout": "把形状和步长组合成可调用的坐标到偏移映射, 本身不持有数据"
  },
  "knowledge_points": [
    "默认步长让首轴连续. 对形状 (3,4), 坐标 (2,3) 的偏移为 2 + 3 * 3 = 11.",
    "显式步长 (5,1) 将同一坐标映射到 2 * 5 + 3 = 13.",
    "传入两个已有布局时, 它们分别成为新布局的两个轴, 各自的偏移相加."
  ],
  "prerequisites": [
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        // layout shape (3, 4), stride 默认为 (1, 3)
        // layout(x, y) == x + 3y
        constexpr auto layout = make_layout(make_shape(_3{}, _4{}));
        static_assert(layout(1, 0) == 1);
        static_assert(layout(2, 3) == 11);
    }
    {
        // layout shape (3, 4), stride (5, 1)
        // layout(x, y) == 5x + y
        constexpr auto shape = make_shape(_3{}, _4{});
        constexpr auto step = make_stride(_5{}, _1{});
        constexpr auto layout = make_layout(shape, step);
        static_assert(layout(0, 0) == 0);
        static_assert(layout(1, 0) == 5);
        static_assert(layout(0, 1) == 1);
        static_assert(layout(2, 3) == 2 * 5 + 3 * 1);
    }
    {
        // rows shape (3,), stride 为 (5,)
        // rows(x) = 5x
        // cols shape (4,), stride 为 (1,)
        // cols(u) = u
        constexpr auto rows = make_layout(_3{}, _5{});
        constexpr auto cols = make_layout(_4{}, _1{});
        constexpr auto layout = make_layout(rows, cols);
        // rows(2) = 10
        // cols(3) = 3
        static_assert(layout(2, 3) == rows(2) + cols(3));
        static_assert(layout(2, 3) == 13);
    }
    int lane = threadIdx.x;
    // grid (4, 8):(9, 1) shape:stride
    // grid(x, y) = 9x + y
    auto grid = make_layout(make_shape(4, 8), make_stride(9, 1));
    assert(grid(lane / 8, lane % 8) == (lane / 8) * 9 + lane % 8);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
