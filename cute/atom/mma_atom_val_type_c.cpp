/* demo-meta
{
  "id": "cute.atom.mma_atom_val_type_c",
  "learned": false,
  "title": "MMA_Atom::ValTypeC · 读取 C 的逻辑元素类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom::ValTypeC": "读取 C 的逻辑元素类型"
  },
  "knowledge_points": [
    "8 位整数输入的乘加使用 32 位有符号累加器。C 类型决定如何解释初始累加器。"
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
    using Element = MMA_Atom::ValTypeC;
    static_assert(std::is_same_v<Element, int32_t>);
}
