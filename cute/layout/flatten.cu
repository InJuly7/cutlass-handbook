/* demo-meta
{
  "id": "cute.layout.flatten",
  "learned": false,
  "title": "flatten · 展开层次形状和布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "flatten": "按原有顺序移除 mode 内的元组层次. 展开布局时形状与步长同步展开."
  },
  "knowledge_points": [
    "用三个展开后的轴核对原有的嵌套坐标, 并验证每点仍映射到原偏移."
  ],
  "prerequisites": [
    "cute.layout.rank",
    "cute.layout.make_layout",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

using namespace cute;

__global__ void probe() {
    auto dims = make_shape(make_shape(_2{}, _3{}), _4{});
    auto steps = make_stride(make_stride(_1{}, _8{}), _2{});
    auto layout = make_layout(dims, steps);
    auto flat = flatten(layout);
    auto shape_flat = flatten(dims);
    static_assert(rank(flat) == 3 && shape(flat) == shape_flat);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 4; ++k)
                assert(flat(i,j,k) == layout(i + 2*j,k));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
