/* demo-meta
{
  "id": "cute.arch.s_registers",
  "learned": false,
  "title": "SRegisters - 一次复制的源操作数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SRegisters": "复制操作声明的源寄存器数组类型."
  },
  "knowledge_points": [
    "以 int4 为访问类型时源操作数为 16 字节."
  ],
  "prerequisites": [
    "cute.atom.universal_copy"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using Op = cute::UniversalCopy<int4>;
    static_assert(sizeof(Op::SRegisters) == 16);
}
