/* demo-meta
{
  "id": "cute.atom.partition_d",
  "learned": false,
  "title": "partition_D · 线程向哪里写",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "partition_D": "取对应的目标视图"
  },
  "knowledge_points": [
    "通过线程 1 的目标视图写入, 原数组只有位置 2 和 3 改变."
  ],
  "prerequisites": [
    "cute.atom.get_thread_slice"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    int data[8]{};
    auto dst = make_tensor(data + 0, make_shape(_8{}));
    auto part = plan.get_thread_slice(1).partition_D(dst);
    part(0) = 20;
    part(1) = 30;
    for (int i = 0; i < 8; ++i)
        assert(data[i] == (i == 2 ? 20 : i == 3 ? 30 : 0));
}
