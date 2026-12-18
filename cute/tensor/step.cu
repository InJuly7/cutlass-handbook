/* demo-meta
{
  "id": "cute.tensor.step",
  "learned": false,
  "title": "Step · 分块时忽略一个轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Step": "用 X 略去不参与当前视图的轴, 让不同张量复用同一分块坐标"
  },
  "knowledge_points": [
    "select<0,2> 从 (4,6,8) 取出 (4,8). Step 中间的 X 忽略第 1 轴, 仅改变这个轴的块号不会改变视图."
  ],
  "prerequisites": [
    "cute.tensor.select",
    "cute.tensor.local_tile"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto shape = make_shape(_4{}, _6{}, _8{});
    auto plane = select<0, 2>(shape);
    static_assert(size<0>(plane) == 4 && size<1>(plane) == 8);
    auto ids = make_identity_tensor(plane);
    auto tile = make_shape(_2{}, _3{}, _4{});
    auto a = local_tile(ids, tile, make_coord(1, 0, 1), Step<_1, X, _1>{});
    auto b = local_tile(ids, tile, make_coord(1, 1, 1), Step<_1, X, _1>{});
    assert(a(0, 0) == make_coord(2, 4));
    assert(a(1, 3) == make_coord(3, 7));
    for (int i = 0; i < size(a); ++i) assert(a(i) == b(i));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
