/* demo-meta
{
  "id": "cute.atom.mma_atom_val_type_a",
  "learned": false,
  "title": "MMA_Atom::ValTypeA · 读取 A 的逻辑元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom::ValTypeA": "读取 A 的逻辑元素类型"
  },
  "knowledge_points": [
    "验证 A 的逻辑元素为有符号 8 位整数，输入寄存器的字宽为 32 位。"
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.atom.sm80_mma",
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Op = SM80_16x8x32_S32S8U8S32_TN;
    using MMA_Atom = cute::MMA_Atom<Op>;
    using Element = MMA_Atom::ValTypeA;
    static_assert(std::is_same_v<Element, int8_t>);
    static_assert(sizeof(Element) == 1);
    static_assert(sizeof(std::remove_extent_t<Op::ARegisters>) == 4);
}
