/* demo-meta
{
  "id": "cute.tensor.flat_divide",
  "learned": false,
  "title": "flat_divide - 将块内轴和块号轴并列",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "flat_divide": "将每个轴分为块内位置和块编号, 先列出所有块内轴, 再列出所有块号轴."
  },
  "knowledge_points": [
    "4x6 按 2x3 分块得到 (2,3,2,2). 块号 (1,1) 内的 (1,2) 对应原坐标 (3,5)."
  ],
  "prerequisites": [
    "cute.tensor.make_identity_tensor",
    "cute.tensor.make_tile",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto ids = make_identity_tensor(make_shape(_4{}, _6{}));
    auto parts = flat_divide(ids, make_tile(_2{}, _3{}));
    static_assert(rank(parts) == 4);
    static_assert(size<0>(parts) == 2 && size<1>(parts) == 3);
    static_assert(size<2>(parts) == 2 && size<3>(parts) == 2);
    assert(parts(1, 2, 1, 1) == make_coord(3, 5));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
