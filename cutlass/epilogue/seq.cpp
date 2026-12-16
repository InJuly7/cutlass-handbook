/* demo-meta
{
  "id": "cutlass.epilogue.seq",
  "learned": false,
  "title": "cute::seq · 用类型表示输入节点编号",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::seq": "把一组编译期整数编码为索引序列, 可表示一行有向边."
  },
  "knowledge_points": [
    "空序列表示没有前驱, 两个编号表示有两个输入."
  ],
  "prerequisites": [
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(cute::seq<>::size() == 0);
    static_assert(cute::seq<0, 1>::size() == 2);
}
