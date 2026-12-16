/* demo-meta
{
  "id": "cute.layout.append",
  "learned": false,
  "title": "append · 把缺少的轴补到指定数量",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "append": "模板参数给出目标轴数, 末尾用指定值填充."
  },
  "knowledge_points": [
    "把二维形状补成三维时, 新增的批次长度为 1. 已有三个轴时不追加."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto dims = append<3>(make_shape(4, 8), 1);
    static_assert(dims == make_shape(4, 8, 1));
    static_assert(append<3>(dims, 9) == dims);
}
