/* demo-meta
{
  "id": "cute.layout.make_inttuple_iter",
  "learned": false,
  "title": "make_inttuple_iter - 用坐标元组作为迭代器的元素",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_inttuple_iter": "用坐标元组作为迭代器的元素"
  },
  "knowledge_points": [
    "迭代器起点保存坐标 (3,5), 索引 (2,4) 按轴相加并返回 (5,9).",
    "也可传入普通整数元组, 构造的迭代器仍支持逐轴相加."
  ],
  "prerequisites": [
    "cute.layout.arithmetic_tuple_iterator",
    "cute.layout.make_arithmetic_tuple",
    "cute.layout.get",
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto iterator = make_inttuple_iter(make_arithmetic_tuple(3,5));
    constexpr auto next = iterator[make_arithmetic_tuple(2,4)];
    static_assert(get<0>(*iterator) == 3 && get<1>(*iterator) == 5);
    static_assert(get<0>(next) == 5 && get<1>(next) == 9);

    {
        auto iter = make_inttuple_iter(make_tuple(1, 2));
        auto shifted = iter[make_tuple(3, 4)];
        assert(get<0>(shifted) == 4 && get<1>(shifted) == 6);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
