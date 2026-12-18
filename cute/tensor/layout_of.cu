/* demo-meta
{
  "id": "cute.tensor.layout_of",
  "learned": false,
  "title": "cute::layout - 通过自由函数取得张量布局",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::layout": "通过自由函数取得张量布局"
  },
  "knowledge_points": [
    "取得整体布局以及单个轴的布局, 核对同一坐标下的偏移."
  ],
  "prerequisites": [
    "cute.tensor.tensor_layout",
    "cute.layout.make_layout",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
using namespace cute;
__global__ void probe() {
    int values[8]{};
    auto view = make_tensor(values + 0, make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{})));
    auto mapping = cute::layout(view);
    auto rows = cute::layout<0>(view);
    assert(mapping(1, 2) == 6 && rows(1) == 4);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
