/* demo-meta
{
  "id": "cute.layout.get_1d_coord",
  "learned": false,
  "title": "Layout::get_1d_coord - 偏移反算线性逻辑坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout::get_1d_coord": "从实际偏移反算按首轴连续顺序编号的逻辑坐标."
  },
  "knowledge_points": [
    "行主序布局 (3,4):(4,1) 的物理偏移 6 对应坐标 (1,2), 逻辑编号为 7.",
    "对任意合法线性逻辑坐标 i, 逆映射 layout(i) 返回 i."
  ],
  "prerequisites": [
    "cute.layout.get_hier_coord",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto row = make_layout(make_shape(3, 4), make_stride(4, 1));
    assert(row.get_1d_coord(6) == 7);
    for (int i = 0; i < 12; ++i)
        assert(row.get_1d_coord(row(i)) == i);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
