/* demo-meta
{
  "id": "cute.layout.recast_layout",
  "learned": false,
  "title": "recast_layout - 按新元素宽度重解释布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "recast_layout": "按新元素宽度重解释布局"
  },
  "knowledge_points": [
    "把每行 8 个 16 位元素重解释成 4 个 32 位元素. 检查 shape 减半, 行步长减半, 字节位置保持一致."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto pixels = make_layout(Shape<_8,_3>{}, Stride<_1,_8>{});
    constexpr auto pairs = recast_layout<uint16_t,uint32_t>(pixels);
    static_assert(size<0>(pairs) == 4 && size<1>(pairs) == 3);
    static_assert(pixels(6,2)*sizeof(uint16_t) == pairs(3,2)*sizeof(uint32_t));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
