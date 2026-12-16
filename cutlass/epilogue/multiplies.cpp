/* demo-meta
{
  "id": "cutlass.epilogue.multiplies",
  "learned": false,
  "title": "multiplies · 两个同类型值相乘",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "multiplies": "提供可作为模板参数传递的乘法函数对象."
  },
  "knowledge_points": [
    "输入 3 和 4 得到 12."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/functional.h>

int main() {
    cutlass::multiplies<int> op;
    assert(op(3, 4) == 12);
}
