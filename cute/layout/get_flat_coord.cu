/* demo-meta
{
  "id": "cute.layout.get_flat_coord",
  "learned": false,
  "title": "Layout::get_flat_coord - 把存储偏移转换为逐轴坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout::get_flat_coord": "用布局的步长反算坐标, 并把层次模式压到每个顶层轴的一个整数."
  },
  "knowledge_points": [
    "嵌套轴与另一轴交错, 按逻辑序号遍历并核对反算的两个顶层坐标."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.get",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

using namespace cute;

__global__ void probe() {
    auto dims = make_shape(make_shape(_2{}, _3{}), _2{});
    auto steps = make_stride(make_stride(_1{}, _4{}), _2{});
    auto layout = make_layout(dims, steps);
    for (int m = 0; m < 6; ++m)
        for (int n = 0; n < 2; ++n) {
            auto coord = layout.get_flat_coord(layout(m,n));
            static_assert(rank(coord) == 2);
            assert(get<0>(coord) == m && get<1>(coord) == n);
        }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
