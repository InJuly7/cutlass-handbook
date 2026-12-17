/* demo-meta
{
  "id": "cute.atom.registers",
  "learned": false,
  "title": "组合 · 核对一个 warp 的寄存器总容量",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "32 个线程的寄存器合计容纳 A 的 16×16, B 的 8×16 和 C 的 16×8 个半精度值."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using H = cutlass::half_t;
    static_assert(std::extent_v<Op::ARegisters> == 4);
    static_assert(std::extent_v<Op::BRegisters> == 2);
    static_assert(std::extent_v<Op::CRegisters> == 2);
    static_assert(std::extent_v<Op::DRegisters> == 2);
    static_assert(sizeof(Op::ARegisters) * 32 == 16 * 16 * sizeof(H));
    static_assert(sizeof(Op::BRegisters) * 32 == 8 * 16 * sizeof(H));
    static_assert(sizeof(Op::CRegisters) * 32 == 16 * 8 * sizeof(H));
    static_assert(sizeof(Op::DRegisters) == sizeof(Op::CRegisters));
}
