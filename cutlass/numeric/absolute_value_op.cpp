/* demo-meta
{
  "id": "cutlass.numeric.absolute_value_op",
  "learned": false,
  "title": "cutlass::absolute_value_op · 逐元素计算标量和数组绝对值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::absolute_value_op": "逐元素计算标量和数组绝对值"
  },
  "knowledge_points": [
    "验证标量 −3 和长度 3 数组中的负数取绝对值，零与正数保持一致。"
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
    const cutlass::Array<float,3> x{-3.f,0.f,5.f};
    const auto y=cutlass::absolute_value_op<cutlass::Array<float,3>>{}(x);
    assert(cutlass::absolute_value_op<float>{}(-3.f)==3.f);
    assert(y[0]==3.f && y[1]==0.f && y[2]==5.f);
}
