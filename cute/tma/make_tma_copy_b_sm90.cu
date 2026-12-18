/* demo-meta
{
  "id": "cute.tma.make_tma_copy_b_sm90",
  "learned": false,
  "title": "make_tma_copy_B_sm90 - 从 MNK 构造 B 操作数的 TMA 计划",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tma_copy_B_sm90": "保留 N 和 K 两轴生成 tile, 多播参与者取自集群 M 轴."
  },
  "knowledge_points": [
    "对于 MNK = (8, 4, 16), 提取 4x16 的 tile. 改变集群 M 轴后, 计划参与者数量从 1 变为 2."
  ],
  "prerequisites": [
    "cute.tma.multicast",
    "cute.atom.tile_size",
    "cute.tensor.make_gmem_ptr"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

int main() {
    float* src;
    auto result = cudaMalloc(&src, 4 * 16 * sizeof(float));
    assert(result == cudaSuccess);
    auto row_first = make_layout(make_shape(_4{}, _16{}), make_stride(_16{}, _1{}));
    auto matrix = make_tensor(make_gmem_ptr(src), row_first);
    auto shape_mnk = make_shape(_8{}, _4{}, _16{});
    auto single = make_tma_copy_B_sm90(SM90_TMA_LOAD{}, matrix, row_first, shape_mnk, make_shape(_1{}, _1{}, _1{}));
    auto pair = make_tma_copy_B_sm90(SM90_TMA_LOAD_MULTICAST{}, matrix, row_first, shape_mnk, make_shape(_2{}, _1{}, _1{}));
    static_assert(tile_size<0>(single) == 4 && tile_size<1>(single) == 16);
    static_assert(size(single) == 1 && size(pair) == 2);
    result = cudaFree(src);
    assert(result == cudaSuccess);
}
