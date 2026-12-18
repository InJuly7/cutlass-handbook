/* demo-meta
{
  "id": "cute.layout.congruent",
  "learned": false,
  "title": "congruent - 比较轴的嵌套结构",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "congruent": "检查两个描述的树形结构是否相同, 不比较每个叶子的数值."
  },
  "knowledge_points": [
    "(3,4) 与步长 (8,1) 结构一致. (3,(2,2)) 和平坦的 (3,4) 不一致."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto flat = make_shape(3, 4);
    constexpr auto nested = make_shape(3, make_shape(2, 2));
    static_assert(congruent(flat, make_stride(8, 1)));
    static_assert(!congruent(flat, nested));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
