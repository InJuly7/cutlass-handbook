/* demo-meta
{
  "id": "cute.layout.arithmetic_tuple_iterator",
  "learned": false,
  "title": "ArithmeticTupleIterator - 把坐标作为迭代器值",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ArithmeticTupleIterator": "保存一个支持逐轴加法的坐标; 解引用返回坐标, 偏移按轴相加."
  },
  "knowledge_points": [
    "从 (3,5) 偏移 (2,4) 得到 (5,9), 原迭代器位置仍为 (3,5)."
  ],
  "prerequisites": [
    "cute.layout.make_arithmetic_tuple",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto pos = make_arithmetic_tuple(3, 5);
    ArithmeticTupleIterator iter(pos);
    auto next = iter[make_arithmetic_tuple(2, 4)];
    assert(get<0>(*iter) == 3 && get<1>(*iter) == 5);
    assert(get<0>(next) == 5 && get<1>(next) == 9);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
