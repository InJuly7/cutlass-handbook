/* demo-meta
{
  "id": "cute.layout.max_alignment",
  "learned": false,
  "title": "max_alignment - 布局允许的元素对齐因子",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "max_alignment": "计算静态形状和步长允许的最大对齐因子, 以元素数为单位."
  },
  "knowledge_points": [
    "连续轴长度 8, 下一轴步长 16 时因子为 8; 下一轴步长 12 时因子为 4."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.coalesce"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto aligned = make_layout(make_shape(_8{}, _3{}), make_stride(_1{}, _16{}));
    auto padded = make_layout(make_shape(_8{}, _3{}), make_stride(_1{}, _12{}));
    static_assert(max_alignment(aligned) == 8);
    static_assert(max_alignment(padded) == 4);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
