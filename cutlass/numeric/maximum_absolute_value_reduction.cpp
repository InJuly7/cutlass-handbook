/* demo-meta
{
  "id": "cutlass.numeric.maximum_absolute_value_reduction",
  "learned": false,
  "title": "maximum_absolute_value_reduction · 将绝对值最大值归约到已有标量",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "maximum_absolute_value_reduction": "将绝对值最大值归约到已有标量"
  },
  "knowledge_points": [
    "用已有标量初始化归约，负值 −7 取绝对值得到 7。更大的初始值 11 保留。"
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
    using Vec = cutlass::Array<float,3>;
    const Vec values{3.f,-7.f,6.f};
    cutlass::maximum_absolute_value_reduction<Vec,true> reduce;
    assert(reduce(1.f,values)==7.f && reduce(11.f,values)==11.f);
    const cutlass::maximum_absolute_value_reduction<float,true> scalar;
    assert(scalar(3.f,-7.f)==7.f);
}
