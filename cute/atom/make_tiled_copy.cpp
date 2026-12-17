/* demo-meta
{
  "id": "cute.atom.make_tiled_copy",
  "learned": false,
  "title": "make_tiled_copy · 把线程布局和值布局组合为复制计划",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tiled_copy": "组合复制原子、线程布局和值布局"
  },
  "knowledge_points": [
    "4 个线程各负责 2 个值. size(plan) 得到线程数 4, 不会发起搬运."
  ],
  "prerequisites": [
    "cute.atom.copy_atom",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));
    static_assert(size(plan) == 4);
}
