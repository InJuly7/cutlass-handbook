/* demo-meta
{
  "id": "cute.layout.downcast",
  "learned": false,
  "title": "downcast - 用更窄元素的单位描述布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "downcast": "把布局的元素宽度缩小 N 倍, 连续轴长度增大, 其他步长乘 N."
  },
  "knowledge_points": [
    "(4,3):(1,6) 的元素宽度减半后, 形状变为 (8,3), 步长变为 (1,12)."
  ],
  "prerequisites": [
    "cute.layout.upcast",
    "cute.layout.stride",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto wide = make_layout(make_shape(_4{}, _3{}), make_stride(_1{}, _6{}));
    auto narrow = downcast<2>(wide);
    static_assert(size<0>(narrow) == 8 && stride<1>(narrow) == 12);
    assert(narrow(6, 2) == 2 * wide(3, 2));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
