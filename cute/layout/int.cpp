/* demo-meta
{
  "id": "cute.layout.int",
  "learned": false,
  "title": "Int - 编译期整数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Int": "把整数值编码在类型中, 使形状和步长可以在编译期确定"
  },
  "knowledge_points": [
    "_3 是 Int<3> 的别名, _3{} 构造这个类型的值. 普通整数 3 的类型是 int."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(Int<3>::value == 3);
    static_assert(_3{} == Int<3>{});
    static_assert(_3{} + _1{} == _4{});
}
