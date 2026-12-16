/* demo-meta
{
  "id": "cute.atom.a_registers",
  "learned": false,
  "title": "ARegisters · 每个线程的 A 寄存器",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ARegisters": "单个线程提供的左输入寄存器数组"
  },
  "knowledge_points": [
    "每个线程持有 4 个 32 位字, 共 16 字节."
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
    static_assert(std::extent_v<Op::ARegisters> == 4);
    static_assert(sizeof(Op::ARegisters) == 16);
}
