/* demo-meta
{
  "id": "cute.layout.compatible",
  "learned": false,
  "title": "compatible - 检查形状能否细分",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "compatible": "检查左侧形状能否被右侧形状按层级细分, 左侧单个整数可匹配右侧同样总大小的嵌套模式."
  },
  "knowledge_points": [
    "(6,4) 可细分为 ((2,3),4), 逆方向不成立; 不同大小也不兼容."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.congruent"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto flat = make_shape(6, 4);
    auto nested = make_shape(make_shape(2, 3), 4);
    assert(compatible(flat, nested));
    assert(!compatible(nested, flat));
    assert(!compatible(flat, make_shape(5, 4)));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
