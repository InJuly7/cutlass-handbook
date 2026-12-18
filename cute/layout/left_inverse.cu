/* demo-meta
{
  "id": "cute.layout.left_inverse",
  "learned": false,
  "title": "left_inverse - 在布局像集上恢复逻辑坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "left_inverse": "在布局像集上恢复逻辑坐标"
  },
  "knowledge_points": [
    "验证含空洞的静态布局满足 inverse(layout(i)) 等于 i. 只遍历实际能产生的物理偏移."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto source = make_layout(Shape<_2,_3>{}, Stride<_4,_1>{});
    constexpr auto inv = left_inverse(source);
    for (int i=0; i<6; ++i) assert(inv(source(i)) == i);
    assert(source(1) == 4);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
