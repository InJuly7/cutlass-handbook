/* demo-meta
{
  "id": "cute.atom.mma_atom",
  "learned": false,
  "title": "MMA_Atom · 读取乘加原子需要的线程数",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom": "把单条乘加操作封装为基本单元"
  },
  "knowledge_points": [
    "ThrID 布局覆盖 32 个线程.",
    "也可以先实例化 MMA_Traits, 再传给 MMA_Atom. 这两种写法得到的线程数相同."
  ],
  "prerequisites": [
    "cute.atom.mma_traits"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    {
        using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
        static_assert(size(Atom::ThrID{}) == 32);
    }
    {
        using Traits = MMA_Traits<SM80_16x8x16_F16F16F16F16_TN>;
        using Atom = MMA_Atom<Traits>;
        static_assert(size(Atom::ThrID{}) == 32);
    }
}
