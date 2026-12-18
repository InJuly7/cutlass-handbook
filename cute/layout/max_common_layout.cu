/* demo-meta
{
  "id": "cute.layout.max_common_layout",
  "learned": false,
  "title": "max_common_layout - 两布局可共用的连续索引段",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "max_common_layout": "提取两个布局共享的静态连续向量对应的逻辑坐标映射."
  },
  "knowledge_points": [
    "相同首轴连续布局共有 4 个连续元素; 首轴连续与末轴连续布局仅共享单元素映射."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.max_common_vector",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto col = make_layout(make_shape(_4{}, _8{}), make_stride(_1{}, _8{}));
    auto row = make_layout(make_shape(_4{}, _8{}), make_stride(_8{}, _1{}));
    auto same = max_common_layout(col, col);
    auto diff = max_common_layout(col, row);
    static_assert(size(same) == 4 && size(diff) == 1);
    for (int i=0; i<4; ++i) assert(col(same(i)) == i);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
