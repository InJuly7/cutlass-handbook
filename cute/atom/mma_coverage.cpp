/* demo-meta
{
  "id": "cute.atom.mma_coverage",
  "learned": false,
  "title": "组合 · 核对输出覆盖和片段大小",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "32 个线程各负责 4 个输出, 16×8 个位置恰好各覆盖一次."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_c"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using Dims = MMA_Traits<Op>::Shape_MNK;
    static_assert(size<2>(Dims{}) == 16);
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
