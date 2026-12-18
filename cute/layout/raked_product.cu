/* demo-meta
{
  "id": "cute.layout.raked_product",
  "learned": false,
  "title": "raked_product - 将布局块交错展开",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "raked_product": "按模式组织块内与块间坐标, 块间子模式放在块内子模式之前."
  },
  "knowledge_points": [
    "两个长度 2 的紧凑布局交错相乘, 顶层坐标子模式为 (block id, inner id), 偏移为 2*block+inner.",
    "二维交错布局中每个轴先走块编号, 再走块内坐标; 块间坐标变快, 仍覆盖 16 个偏移."
  ],
  "prerequisites": [
    "cute.layout.logical_product",
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto inner = make_layout(_2{});
    auto blocks = make_layout(_2{});
    auto interleaved = raked_product(inner, blocks);
    assert(interleaved(0) == 0);
    assert(interleaved(1) == 2);
    assert(interleaved(2) == 1);
    assert(interleaved(3) == 3);

    {
        auto inner = make_layout(make_shape(_2{}, _2{}));
        auto blocks = make_layout(make_shape(_2{}, _2{}));
        auto result = raked_product(inner, blocks);
        for (int i=0; i<16; ++i) {
            int m = i % 2, n = (i / 2) % 2;
            int r = (i / 4) % 2, s = i / 8;
            assert(result(r+2*m, s+2*n) == m+2*n+4*(r+2*s));
        }
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
