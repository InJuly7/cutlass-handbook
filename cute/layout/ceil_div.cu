/* demo-meta
{
  "id": "cute.layout.ceil_div",
  "learned": false,
  "title": "ceil_div - 计算覆盖范围所需的块数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ceil_div": "对非负长度和正块长计算向上取整的商, 也可逐轴处理形状."
  },
  "knowledge_points": [
    "长度 17 分成 8 个元素一块需要 3 块, 长度 16 恰好需要 2 块."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    static_assert(cute::ceil_div(17, 8) == 3);
    static_assert(cute::ceil_div(16, 8) == 2);
    constexpr auto grid = cute::ceil_div(make_shape(17, 16), make_shape(8, 8));
    static_assert(grid == make_shape(3, 2));
    int count = threadIdx.x + 1;
    assert(cute::ceil_div(count, 8) == (count + 7) / 8);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
