/* demo-meta
{
  "id": "cute.layout.flat_product",
  "learned": false,
  "title": "flat_product - 把块内模式与块间模式展开到同一层",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "flat_product": "把块内模式与块间模式展开到同一层"
  },
  "knowledge_points": [
    "按两个轴复制 2x2 的块, 验证结果有四个顶层模式, 每个顶层模式分别表示块内或块间坐标.",
    "按模式 tiler 的块内, 块间坐标全部展开成四个顶层轴. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.make_layout",
    "cute.layout.rank",
    "cute.layout.size",
    "cute.layout.make_tuple",
    "cute.layout.make_stride"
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
    constexpr auto flat = flat_product(block,tiler);
    static_assert(rank(flat) == 4 && size(flat) == 16);
    static_assert(flat(1,1,0,0) == 3);
    static_assert(flat(0,0,1,1) == 12);

    {
        auto base = make_layout(make_shape(_2{}, _5{}), make_stride(_5{}, _1{}));
        auto per_mode = make_tuple(make_layout(_3{}, _5{}), make_layout(_4{}, _6{}));
        auto result = flat_product(base, per_mode);
        assert(result(1,3,2,1) == 58);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
