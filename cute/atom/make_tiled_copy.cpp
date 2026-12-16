/* demo-meta
{
  "id": "cute.atom.make_tiled_copy",
  "learned": false,
  "title": "Copy_Atom / UniversalCopy / make_tiled_copy / partition_S / partition_D / get_thread_slice · 把复制分配给线程",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "Copy_Atom": "把一次复制操作和元素类型绑定",
    "UniversalCopy": "用指定访问类型做一次普通赋值",
    "make_tiled_copy": "组合复制原子、线程布局和值布局",
    "partition_S": "取当前线程的源视图",
    "partition_D": "取对应的目标视图",
    "get_thread_slice": "按线程编号取得复制对象, 用它分别划分源和目标."
  },
  "knowledge_points": [
    "2×2 的线程网格配合每线程 2×1 个值, 共覆盖 8 个元素. 线程 t 的片段包含 2t+1 和 2t+2."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.tensor.local_partition"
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
