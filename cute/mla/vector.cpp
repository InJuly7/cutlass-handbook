/* demo-meta
{
  "id": "cute.mla.vector",
  "learned": false,
  "title": "按 128 位重新划分 FP16 行",
  "standard": "c++17",
  "section": "cute/mla",
  "kind": "host",
  "tags": [
    "flashinfer",
    "vector"
  ],
  "knowledge_points": [
    "recast 沿连续轴把 8 个 half 合成一个访问单位",
    "local_partition 在新单位上分工, 不能继续用原元素数作边界"
  ],
  "prerequisites": [
    "cute.copy.tail"
  ],
  "references": [
    "https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L213-L234"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    // 起点对齐, 每行 16 个 half, 行跨度也是 16 字节的倍数.
    alignas(16) cutlass::half_t data[4 * 16]{};
    auto layout = make_layout(make_shape(_4{}, _16{}), GenRowMajor{});
    auto q = make_tensor(data + 0, layout);
    auto words = recast<cute::uint128_t>(q);
    static_assert(size<0>(words) == 4 && size<1>(words) == 2);
    auto threads = make_layout(make_shape(_2{}, _2{}), GenRowMajor{});
    for (int t = 0; t < 4; ++t) {
        auto part = local_partition(words, threads, t);
        static_assert(size<0>(part) == 2 && size<1>(part) == 1);
        assert(static_cast<void*>(part.data()) ==
               static_cast<void*>(data + (t/2)*16 + (t%2)*8));
    }
}
