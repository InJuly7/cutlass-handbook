/* demo-meta
{
  "id": "cute.tensor.local_tile",
  "learned": false,
  "title": "local_tile · 按块坐标选取元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "local_tile": "按块形状和块坐标取局部视图, 未固定的块坐标成为保留轴"
  },
  "knowledge_points": [
    "对 4×8 的坐标张量取 2×4 的块, 行块固定为 1. 两个列块交界处的原坐标分别为 (2,3) 和 (2,4).",
    "两个块坐标都指定时, 结果仅保留块内的两个轴. 块号 (1,1) 的左上角是 (2,4)."
  ],
  "prerequisites": [
    "cute.tensor.tiled_divide",
    "cute.tensor.make_tile",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto ids = make_identity_tensor(make_shape(_4{}, _8{}));
        auto a = local_tile(ids, make_tile(_2{}, _4{}), make_coord(1, _));
        static_assert(size<2>(a) == 2);
        assert(a(0, 3, 0) == make_coord(2, 3));
        assert(a(0, 0, 1) == make_coord(2, 4));
    }
    {
        auto ids = make_identity_tensor(make_shape(_4{}, _8{}));
        auto block = local_tile(ids, make_tile(2, 4), make_coord(1, 1));
        static_assert(rank(block) == 2);
        assert(block(0, 0) == make_coord(2, 4));
        assert(block(1, 3) == make_coord(3, 7));
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
