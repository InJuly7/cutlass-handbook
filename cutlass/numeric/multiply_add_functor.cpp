/* demo-meta
{
  "id": "cutlass.numeric.multiply_add_functor",
  "learned": false,
  "title": "cutlass::multiply_add · 为每个片段元素执行乘加累积",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::multiply_add": "为每个片段元素执行乘加累积"
  },
  "knowledge_points": [
    "逐个核对 a×b+c，数组分量互不影响。这里使用可精确表示的输入和输出。"
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/array.h>

int main() {
    using Vec = cutlass::Array<float,2>;
    const Vec a{2.f,-4.f}, b{3.f,2.f}, c{1.f,5.f};
    const auto out=cutlass::multiply_add<Vec>{}(a,b,c);
    assert(out[0]==7.f && out[1]==-3.f);
}
