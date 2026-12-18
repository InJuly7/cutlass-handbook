/* demo-meta
{
  "id": "cute.layout.scaled_basis",
  "learned": false,
  "title": "ScaledBasis - 把标量附到分层坐标指定的叶子位置",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledBasis": "把标量附到分层坐标指定的叶子位置"
  },
  "knowledge_points": [
    "ScaledBasis<int,1>{7} 加到坐标 (0,0) 后, 只有第 1 轴变为 7.",
    "E<0> 是系数为 1, 位置为第 0 轴的 ScaledBasis 别名."
  ],
  "prerequisites": [
    "cute.layout.make_arithmetic_tuple",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>

__global__ void probe() {
    using namespace cute;
    auto zero = make_arithmetic_tuple(0, 0);
    auto coord = zero + ScaledBasis<int, 1>{7};
    assert(get<0>(coord) == 0 && get<1>(coord) == 7);
    auto unit = zero + E<0>{};
    assert(get<0>(unit) == 1 && get<1>(unit) == 0);
}


int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
