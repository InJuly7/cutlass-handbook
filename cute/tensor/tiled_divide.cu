/* demo-meta
{
  "id": "cute.tensor.tiled_divide",
  "learned": false,
  "title": "tiled_divide - 块内位置与块编号",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tiled_divide": "把张量切成重复的小块, 首个模式表示块内坐标, 后续模式选择块"
  },
  "knowledge_points": [
    "长度 8 按 4 拆成两块. 第 1 号块的局部下标 0 对应原下标 4."
  ],
  "prerequisites": [
    "cute.tensor.make_identity_tensor",
    "cute.layout.logical_divide"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto ids = make_identity_tensor(make_shape(_8{}));
    auto tiles = tiled_divide(ids, make_shape(_4{}));
    static_assert(size<0>(tiles) == 4 && size<1>(tiles) == 2);
    auto second = tiles(make_coord(_), 1);
    assert(get<0>(second(0)) == 4);
    assert(get<0>(second(3)) == 7);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
