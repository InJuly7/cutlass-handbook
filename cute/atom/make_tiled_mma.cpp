/* demo-meta
{
  "id": "cute.atom.make_tiled_mma",
  "learned": false,
  "title": "MMA_Traits / MMA_Atom / make_tiled_mma / partition_C / partition_fragment_C · 区分输出视图和私有片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "MMA_Traits": "描述乘加指令的形状和分工",
    "MMA_Atom": "把单条乘加操作封装为基本单元",
    "make_tiled_mma": "将基本单元组织为线程协作的乘加布局",
    "partition_C": "取得线程负责的输出视图",
    "partition_fragment_C": "创建该线程独立的输出片段"
  },
  "knowledge_points": [
    "MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8",
    "partition_C 和 partition_fragment_C 分别给出共享视图和私有存储"
  ],
  "prerequisites": [
    "cute.algorithm.gemm",
    "cute.atom.make_tiled_copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using Shape = MMA_Traits<Op>::Shape_MNK;
    static_assert(size<2>(Shape{}) == 16);
    auto mma = make_tiled_mma(MMA_Atom<Op>{});
    static_assert(size(mma) == 32);
    cutlass::half_t storage[128]{};
    auto c = make_tensor(storage + 0, make_shape(_16{}, _8{}));
    int hits[128]{};
    for (int lane = 0; lane < 32; ++lane) {
        auto thr = mma.get_slice(lane);
        auto view = thr.partition_C(c);
        auto regs = thr.partition_fragment_C(c);
        static_assert(size(regs) == 4 && size(view) == 4);
        for (int i = 0; i < 4; ++i)
            ++hits[&view(i) - storage];
    }
    for (int count : hits) assert(count == 1);
}
