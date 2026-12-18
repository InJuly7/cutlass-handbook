/* demo-meta
{
  "id": "cute.tensor.make_coord",
  "learned": false,
  "title": "make_coord · 用一组下标定位元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_coord": "把各轴索引组合成一个坐标"
  },
  "knowledge_points": [
    "把 (1,2) 作为整体传入和分开传入, 定位到同一个元素."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto a = make_tensor<int>(make_shape(_3{}, _4{}));
    auto pos = make_coord(1, 2);
    a(pos) = 8;
    assert(a(1, 2) == 8);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
