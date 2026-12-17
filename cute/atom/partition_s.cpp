/* demo-meta
{
  "id": "cute.atom.partition_s",
  "learned": false,
  "title": "partition_S · 线程从哪里读",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "partition_S": "取当前线程的源视图"
  },
  "knowledge_points": [
    "线程 1 对应源坐标 2 和 3, 划分视图不执行复制."
  ],
  "prerequisites": [
    "cute.atom.get_thread_slice",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    auto coords = make_identity_tensor(make_shape(_8{}));
    auto part = plan.get_thread_slice(1).partition_S(coords);
    assert(get<0>(part(0)) == 2);
    assert(get<0>(part(1)) == 3);
}
