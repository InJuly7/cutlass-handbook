/* demo-meta
{
  "id": "cute.layout.make_basis_like",
  "learned": false,
  "title": "make_basis_like · 为嵌套坐标的每个叶子构造单位基",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_basis_like": "为嵌套坐标的每个叶子构造单位基"
  },
  "knowledge_points": [
    "验证不同轴的单位基可以分别写入坐标元组的第一组第二项和第二组第一项。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto bases = make_basis_like(Shape<Shape<_2,_3>,Shape<_4>>{});
    constexpr auto coord = 5 * get<0,1>(bases) + 7 * get<1,0>(bases);
    static_assert(get<0,0>(coord) == 0 && get<0,1>(coord) == 5 && get<1,0>(coord) == 7);
}
