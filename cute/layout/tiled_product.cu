/* demo-meta
{
  "id": "cute.layout.tiled_product",
  "learned": false,
  "title": "tiled_product - 保留块内组并展开块间模式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tiled_product": "在 zipped_product 的基础上将块间坐标展开成各个顶层轴."
  },
  "knowledge_points": [
    "块内坐标 (1,1), 两个块间坐标 (1,1) 映射到偏移 15; 顶层秩为 3.",
    "按模式 tiler 的块间坐标作为两个独立的顶层轴. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58."
  ],
  "prerequisites": [
    "cute.layout.zipped_product",
    "cute.layout.make_tuple",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto block = make_layout(make_shape(_2{}, _2{}));
    auto tiles = make_layout(make_shape(_2{}, _2{}));
    auto result = tiled_product(block, tiles);
    static_assert(rank(result) == 3);
    assert(result(make_tuple(1, 1), 1, 1) == 15);

    {
        auto base = make_layout(make_shape(_2{}, _5{}), make_stride(_5{}, _1{}));
        auto per_mode = make_tuple(make_layout(_3{}, _5{}), make_layout(_4{}, _6{}));
        auto result = tiled_product(base, per_mode);
        assert(result(make_tuple(1,3), 2, 1) == 58);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
