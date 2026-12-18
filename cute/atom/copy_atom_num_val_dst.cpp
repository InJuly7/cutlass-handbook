/* demo-meta
{
  "id": "cute.atom.copy_atom_num_val_dst",
  "learned": false,
  "title": "Copy_Atom::NumValDst - 目标操作数中包含的逻辑元素数",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Atom::NumValDst": "目标操作数中包含的逻辑元素数."
  },
  "knowledge_points": [
    "float 的 16 字节访问包含 4 个元素; 32 位访问按 half_t 解释包含 2 个元素."
  ],
  "prerequisites": [
    "cute.atom.copy_atom",
    "cute.tensor.uint128"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Copy_Atom = cute::Copy_Atom<UniversalCopy<uint128_t>, float>;
    using Half = cute::Copy_Atom<UniversalCopy<int>, cutlass::half_t>;
    static_assert(Copy_Atom::NumValDst == 4);
    static_assert(Half::NumValDst == 2);
}
