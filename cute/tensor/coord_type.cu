/* demo-meta
{
  "id": "cute.tensor.coord_type",
  "learned": false,
  "title": "cute::Coord - 显式构造坐标类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::Coord": "显式构造坐标类型"
  },
  "knowledge_points": [
    "编译期坐标轴可以混合动态坐标; 构造结果与 make_coord 一致."
  ],
  "prerequisites": [
    "cute.tensor.make_coord",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>
using namespace cute;
__global__ void probe() {
    auto point = cute::Coord<_1, int>{_1{}, 2};
    static_assert(std::is_same_v<decltype(point), decltype(make_coord(_1{}, 2))>);
    assert(get<0>(point) == 1 && get<1>(point) == 2);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
