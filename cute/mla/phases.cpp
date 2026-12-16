/* demo-meta
{
  "id": "cute.mla.phases",
  "learned": false,
  "title": "同一解码过程切换两种 MMA",
  "standard": "c++17",
  "section": "cute/mla",
  "kind": "host",
  "tags": [
    "flashinfer",
    "phases"
  ],
  "knowledge_points": [
    "分数阶段用 K=16 的原子, 输出阶段改用 K=8",
    "改变 warp 网格会改变覆盖的 M,N 范围及线程数"
  ],
  "prerequisites": [
    "cute.atom.mma"
  ],
  "references": [
    "https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L236-L250",
    "https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L280-L294"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto scores = make_tiled_mma(MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>{},
        make_layout(Shape<_2,_1,_1>{}, LayoutRight{}));
    auto output = make_tiled_mma(MMA_Atom<SM80_16x8x8_F32F16F16F32_TN>{},
        make_layout(Shape<_2,_2,_1>{}, LayoutRight{}));
    static_assert(size(scores) == 64 && size(output) == 128);
    static_assert(tile_size<0>(scores) == 32 && tile_size<0>(output) == 32);
    static_assert(tile_size<1>(scores) == 8 && tile_size<1>(output) == 16);
    static_assert(tile_size<2>(scores) == 16 && tile_size<2>(output) == 8);
}
