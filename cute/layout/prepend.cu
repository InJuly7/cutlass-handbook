/* demo-meta
{
  "id": "cute.layout.prepend",
  "learned": false,
  "title": "prepend - 在前端拼入或填充模式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "prepend": "在元组前端拼入值或填充到指定 rank. 布局重载同步处理形状和步长."
  },
  "knowledge_points": [
    "核对元组尾部顺序, 再验证布局前端填充同时保留各模式的形状和步长."
  ],
  "prerequisites": [
    "cute.layout.make_tuple",
    "cute.layout.get",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    using namespace cute;
    constexpr auto tail = make_tuple(_2{}, _3{});
    constexpr auto joined = prepend(tail, _1{});
    constexpr auto padded = prepend<4>(tail, _5{});
    static_assert(get<0>(joined) == 1 && get<1>(joined) == 2 && get<2>(joined) == 3);
    static_assert(get<0>(padded) == 5 && get<1>(padded) == 5);
    static_assert(get<2>(padded) == 2 && get<3>(padded) == 3);

    constexpr auto expanded = prepend<3>(make_layout(_2{}, _1{}), make_layout(_4{}, _3{}));
    static_assert(expanded(_1{}, _2{}, _1{}) == 10);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
