/* demo-meta
{
  "id": "cute.layout.as_arithmetic_tuple",
  "learned": false,
  "title": "as_arithmetic_tuple · 使坐标可以逐分量相加",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "as_arithmetic_tuple": "保留整数元组的层级，将每层转换为支持坐标算术的元组。"
  },
  "knowledge_points": [
    "将全零偏移与嵌套坐标相加，再叠加一组位移，验证每个轴保留对应关系。"
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.repeat_like",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

int main() {
    const auto base = cute::make_shape(cute::make_shape(2, 3), 4);
    const auto zeros = cute::as_arithmetic_tuple(cute::repeat_like(base, 0));
    const auto offset = zeros + base;
    const auto shifted = offset + cute::make_shape(cute::make_shape(1, 2), 3);
    assert((cute::get<0, 0>(shifted) == 3));
    assert((cute::get<0, 1>(shifted) == 5));
    assert(cute::get<1>(shifted) == 7);
}
