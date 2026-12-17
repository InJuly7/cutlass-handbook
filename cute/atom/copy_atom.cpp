/* demo-meta
{
  "id": "cute.atom.copy_atom",
  "learned": false,
  "title": "Copy_Atom · 一次操作对应多少个值",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Atom": "把一次复制操作和元素类型绑定"
  },
  "knowledge_points": [
    "同为 float 元素, 标量访问取一个值, 16 字节访问取四个值.",
    "Copy_Atom 也可接收显式 Copy_Traits. 将 32 位访问解释为 half_t 时一次对应两个值."
  ],
  "prerequisites": [
    "cute.atom.universal_copy",
    "cutlass.numeric.aligned_array",
    "cute.atom.copy_traits",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    {
        using Scalar = Copy_Atom<UniversalCopy<float>, float>;
        using Pack = cutlass::AlignedArray<float, 4>;
        using Vector = Copy_Atom<UniversalCopy<Pack>, float>;
        static_assert(Scalar::NumValSrc == 1 && Scalar::NumValDst == 1);
        static_assert(Vector::NumValSrc == 4 && Vector::NumValDst == 4);
    }
    {
        using Traits = Copy_Traits<UniversalCopy<int>>;
        using Atom = Copy_Atom<Traits, cutlass::half_t>;
        static_assert(Atom::NumValSrc == 2 && Atom::NumValDst == 2);
    }
}
