/* demo-meta
{
  "id": "cute.atom.mma_atom_val_type_b",
  "learned": false,
  "title": "MMA_Atom::ValTypeB · 读取 B 的逻辑元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom::ValTypeB": "读取 B 的逻辑元素类型"
  },
  "knowledge_points": [
    "验证 B 的无符号 8 位元素可与 A 的有符号元素配对，输入寄存器的字宽仍为 32 位。"
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.atom.sm80_mma",
    "cute.atom.b_registers",
    "cute.atom.a_registers",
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
    using Element = MMA_Atom::ValTypeB;
    static_assert(std::is_same_v<Element, uint8_t>);
    static_assert(sizeof(Element) == 1);
    static_assert(sizeof(std::remove_extent_t<Op::BRegisters>) == 4);
}
