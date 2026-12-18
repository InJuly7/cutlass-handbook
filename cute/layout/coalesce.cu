/* demo-meta
{
  "id": "cute.layout.coalesce",
  "learned": false,
  "title": "coalesce - 合并可线性表达的相邻模式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "coalesce": "简化布局层次, 保持按逻辑线性索引访问时的偏移."
  },
  "knowledge_points": [
    "紧凑的 4x2 视图合成一轴. 第二轴带填充时保留两轴, 每个逻辑索引仍映射到原地址.",
    "第二参数给出各顶层模式的 profile. 对 (2,(3,4)) 按 (1,1) 分别合并, 得到 (2,12), 保持两轴以及原偏移."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.rank",
    "cute.layout.size",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto dims = make_shape(_4{}, _2{});
    auto dense = make_layout(dims, make_stride(_1{}, _4{}));
    auto pitched = make_layout(dims, make_stride(_1{}, _8{}));
    auto flat = coalesce(dense);
    auto separate = coalesce(pitched);
    static_assert(rank(flat) == 1);
    static_assert(rank(separate) == 2);
    for (int i = 0; i < size(dense); ++i) {
        assert(flat(i) == dense(i));
        assert(separate(i) == pitched(i));
    }
    assert(separate(4) == 8);

    auto nested = make_layout(make_shape(_2{}, make_shape(_3{}, _4{})));
    auto by_mode = coalesce(nested, make_shape(_1{}, _1{}));
    static_assert(rank(by_mode) == 2 && size<0>(by_mode) == 2 && size<1>(by_mode) == 12);
    for (int i = 0; i < size(nested); ++i) assert(by_mode(i) == nested(i));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
