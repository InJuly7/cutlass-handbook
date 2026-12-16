/* demo-meta
{
  "id": "cutlass.epilogue.multiply_add",
  "learned": false,
  "title": "homogeneous_multiply_add · 三个同类型值的乘加",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "homogeneous_multiply_add": "函数对象接收 a,b,c 并返回 a × b + c."
  },
  "knowledge_points": [
    "输入 3,4,5 得到 17."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/functional.h>

int main() {
    cutlass::homogeneous_multiply_add<int> op;
    assert(op(3, 4, 5) == 17);
}
