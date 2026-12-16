/* demo-meta
{
  "id": "cutlass.pipeline.bytes",
  "learned": false,
  "title": "TMA 一次到达应登记多少字节",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "host",
  "tags": [
    "cfx-article-src",
    "bytes"
  ],
  "knowledge_points": [
    "tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage",
    "cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B"
  ],
  "prerequisites": [
    "cute.layout.swizzle"
  ],
  "references": [
    "https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L365-L377",
    "https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L157-L162",
    "https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L192-L202"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    using Atom = GMMA::Layout_K_SW128_Atom<H>;
    auto a = tile_to_shape(Atom{}, make_shape(_128{}, _64{}, _2{}));
    auto b = tile_to_shape(Atom{}, make_shape(_64{}, _64{}, _2{}));
    constexpr int tx = (size(a(_, _, 0)) + size(b(_, _, 0))) * sizeof(H);
    static_assert(tx == 24576);
    static_assert((cosize(a) + cosize(b)) * sizeof(H) == 2 * tx);
}
