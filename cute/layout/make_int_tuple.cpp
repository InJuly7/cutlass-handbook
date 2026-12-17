/* demo-meta
{
  "id": "cute.layout.make_int_tuple",
  "learned": false,
  "title": "make_int_tuple · 从运行期数组补齐固定秩元组",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_int_tuple": "从运行期数组补齐固定秩元组"
  },
  "knowledge_points": [
    "源数组只提供 2 个元素，把结果扩展到秩 4，并验证后两个位置填默认值。"
  ],
  "prerequisites": [
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int dims[]{6,3};
    auto padded = make_int_tuple<4>(dims,2,1);
    assert(get<0>(padded) == 6 && get<1>(padded) == 3);
    assert(get<2>(padded) == 1 && get<3>(padded) == 1);
}
