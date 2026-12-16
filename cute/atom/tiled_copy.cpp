/* demo-meta
{
  "id": "cute.atom.tiled_copy",
  "learned": false,
  "title": "组合 · 按线程配对源、片段和目标",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "4 个线程各经独立片段复制 2 个值. 线程 t 搬运 2t+1 和 2t+2."
  ],
  "prerequisites": [
    "cute.atom.partition_s",
    "cute.atom.partition_d"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int src[] = {1,2,3,4,5,6,7,8}, dst[8]{};
    auto shape = make_shape(_4{}, _2{});
    auto a = make_tensor(src + 0, shape);
    auto b = make_tensor(dst + 0, shape);
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(make_shape(_2{}, _2{})),
                                make_layout(make_shape(_2{}, _1{})));
    for (int t = 0; t < 4; ++t) {
        auto thr = plan.get_thread_slice(t);
        auto x = thr.partition_S(a);
        auto y = thr.partition_D(b);
        auto frag = make_fragment_like(y);
        copy(plan, x, frag);
        assert(frag(0) == 2 * t + 1 && frag(1) == 2 * t + 2);
        copy(plan, frag, y);
    }
    for (int i = 0; i < 8; ++i) assert(dst[i] == src[i]);
}
