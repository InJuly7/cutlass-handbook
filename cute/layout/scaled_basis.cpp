/* demo-meta
{
  "id": "cute.layout.scaled_basis",
  "learned": false,
  "title": "ScaledBasis · 把标量附到分层坐标指定的叶子位置",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ScaledBasis": "把标量附到分层坐标指定的叶子位置"
  },
  "knowledge_points": [
    "将值 7 挂到坐标层级 (1,0)，转换为 ArithmeticTuple，并检查相邻叶子的零与目标值。"
  ],
  "prerequisites": [
    "cute.layout.as_arithmetic_tuple",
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

int main() {
    constexpr cute::ScaledBasis<int,1,0> axis(7);
    const auto coord=cute::as_arithmetic_tuple(axis);
    static_assert(axis.value()==7);
    assert((cute::get<0>(coord)==0 && cute::get<1,0>(coord)==7));
}
