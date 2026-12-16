/* demo-meta
{
  "id": "cutlass.epilogue.minus",
  "learned": false,
  "title": "minus · 逐元素减法",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "minus": "可传给计算节点的二元函数对象."
  },
  "knowledge_points": [
    "用两个不同的整数核对操作数顺序."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/functional.h>

using namespace cute;

int main() {
    cutlass::minus<int> op;
    assert(op(8, 3) == 8 - 3);
}
