/* demo-meta
{
  "id": "cute.layout.blocked_product",
  "learned": false,
  "title": "blocked_product - 按轴保留块内与块间坐标的层次",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "blocked_product": "按轴保留块内与块间坐标的层次"
  },
  "knowledge_points": [
    "重复 2x2 的块, 结果仍为两个顶层轴. 每个轴同时含块内和块索引, 验证一处非零坐标.",
    "二维块的每个轴先走块内坐标, 再走块间编号, 所得偏移为块内偏移加上块大小乘块号."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.make_layout",
    "cute.layout.make_tuple",
    "cute.layout.rank",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto block = make_layout(Shape<_2,_2>{});
    constexpr auto tiler = make_layout(Shape<_2,_2>{});
    constexpr auto blocked = blocked_product(block,tiler);
    static_assert(rank(blocked) == 2 && rank<0>(blocked) == 2 && rank<1>(blocked) == 2);
    static_assert(size(blocked) == 16);
    constexpr auto last = make_tuple(make_tuple(1,1),make_tuple(1,1));
    static_assert(blocked(last) == 15);

    {
        auto inner = make_layout(make_shape(_2{}, _2{}));
        auto blocks = make_layout(make_shape(_2{}, _2{}));
        auto result = blocked_product(inner, blocks);
        for (int i=0; i<16; ++i) {
            int m = i % 2, n = (i / 2) % 2;
            int r = (i / 4) % 2, s = i / 8;
            assert(result(m+2*r, n+2*s) == m+2*n+4*(r+2*s));
        }
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
