/* demo-meta
{
  "id": "cute.atom.mma",
  "learned": false,
  "title": "从 SM80 指令推导每个 lane 的输出",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "tags": [
    "cute-gemm",
    "mma",
    "lei"
  ],
  "knowledge_points": [
    "MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8",
    "partition_C 和 partition_fragment_C 分别给出共享视图和私有存储"
  ],
  "prerequisites": [
    "cute.atom.k_tiles"
  ],
  "references": [
    "https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L244-L263",
    "https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L25-L39",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L74-L76",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L99-L104",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L141-L148"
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
