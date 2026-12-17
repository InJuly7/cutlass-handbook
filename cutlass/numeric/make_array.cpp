/* demo-meta
{
  "id": "cutlass.numeric.make_array",
  "learned": false,
  "title": "cutlass::make_Array · 从元素推导固定长度数组",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::make_Array": "从同类型实参推导 Array 的元素类型与长度, 按实参顺序保存元素."
  },
  "knowledge_points": [
    "核对单元素和四元素重载的返回类型. 四个元素的下标顺序与传入顺序一致."
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/array.h>

int main() {
    auto scalar = cutlass::make_Array(9);
    static_assert(std::is_same_v<decltype(scalar), cutlass::Array<int, 1>>);
    assert(scalar[0] == 9);
    auto vector = cutlass::make_Array(1.f, -2.f, 7.f, 0.f);
    static_assert(std::is_same_v<decltype(vector), cutlass::Array<float, 4>>);
    assert(vector[0] == 1.f && vector[1] == -2.f);
    assert(vector[2] == 7.f && vector[3] == 0.f);
}
