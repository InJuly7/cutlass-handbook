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
    "ThrID 布局覆盖 32 个线程."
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
    using Atom = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    static_assert(size(Atom::ThrID{}) == 32);
}
