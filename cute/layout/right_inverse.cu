/* demo-meta
{
  "id": "cute.layout.right_inverse",
  "learned": false,
  "title": "right_inverse · 反求紧凑偏移对应的输入编号",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "right_inverse": "为原布局可连续覆盖的偏移段构造右逆, 使 layout(inverse(i)) 等于 i."
  },
  "knowledge_points": [
    "紧凑行主布局对所有偏移可逆. 行间存在填充时, 右逆只覆盖起始的连续段."
  ],
  "prerequisites": [
    "cute.layout.make_stride",
    "cute.layout.size",
    "cute.layout.coalesce"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

using namespace cute;
__global__ void probe() {
    auto dims = make_shape(_3{}, _4{});
    auto compact = make_layout(dims, make_stride(_4{}, _1{}));
    auto padded = make_layout(dims, make_stride(_8{}, _1{}));
    auto all = right_inverse(compact);
    auto prefix = right_inverse(padded);
    static_assert(size(all) == 12 && size(prefix) == 4);
    assert(all(1) == 3);
    for (int i = 0; i < size(all); ++i) assert(compact(all(i)) == i);
    for (int i = 0; i < size(prefix); ++i) assert(padded(prefix(i)) == i);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
