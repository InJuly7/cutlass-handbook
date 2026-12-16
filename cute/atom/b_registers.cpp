/* demo-meta
{
  "id": "cute.atom.b_registers",
  "learned": false,
  "title": "BRegisters · 每个线程的 B 寄存器",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "BRegisters": "单个线程提供的右输入寄存器数组"
  },
  "knowledge_points": [
    "每个线程持有 2 个 32 位字, 共 8 字节."
  ],
  "prerequisites": [
    "cute.atom.sm80_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    static_assert(std::extent_v<Op::BRegisters> == 2);
    static_assert(sizeof(Op::BRegisters) == 8);
}
