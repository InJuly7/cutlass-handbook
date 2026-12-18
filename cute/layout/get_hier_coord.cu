/* demo-meta
{
  "id": "cute.layout.get_hier_coord",
  "learned": false,
  "title": "Layout::get_hier_coord - 从紧凑布局的偏移反算分层坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout::get_hier_coord": "从紧凑布局的偏移反算分层坐标"
  },
  "knowledge_points": [
    "输入连续偏移 17, 恢复分层坐标 ((1,2),2), 并用原布局映射回 17."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.get",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto packed = make_layout(Shape<Shape<_2,_3>,_4>{}, Stride<Stride<_1,_2>,_6>{});
    constexpr auto coord = packed.get_hier_coord(17);
    static_assert(get<0,0>(coord) == 1 && get<0,1>(coord) == 2 && get<1>(coord) == 2);
    static_assert(packed(coord) == 17);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
