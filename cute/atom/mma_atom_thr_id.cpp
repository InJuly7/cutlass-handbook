/* demo-meta
{
  "id": "cute.atom.mma_atom_thr_id",
  "learned": false,
  "title": "MMA_Atom::ThrID - 读取参与线程的布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom::ThrID": "描述一个乘加原子中参与线程的编号映射."
  },
  "knowledge_points": [
    "mma.sync 的线程布局包含 32 个位置."
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.layout.size"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using MMA_Atom = cute::MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
    static_assert(size(MMA_Atom::ThrID{}) == 32);
}
