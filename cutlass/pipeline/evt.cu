/* demo-meta
{
  "id": "cutlass.pipeline.evt",
  "learned": false,
  "title": "把线性组合写成嵌套 EVT",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "tags": [
    "cfx-article-src",
    "evt"
  ],
  "knowledge_points": [
    "Sm90AccFetch 与标量广播组成乘法子树",
    "Sm90SrcFetch 读取 C, 根节点按 beta,C,子树,操作参数的顺序初始化"
  ],
  "prerequisites": [
    "cutlass.pipeline.state"
  ],
  "references": [
    "https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L547-L578"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cutlass::epilogue::fusion;
constexpr auto rounding = cutlass::FloatRoundStyle::round_to_nearest;
using Scalar = Sm90ScalarBroadcast<float>;
using Scale = Sm90EVT<Sm90Compute<cutlass::multiplies, float, float, rounding>,
                      Scalar, Sm90AccFetch>;
using Output = Sm90EVT<Sm90Compute<cutlass::homogeneous_multiply_add,
                                   float, float, rounding>,
                       Scalar, Sm90SrcFetch<float>, Scale>;

int main() {
    float alpha = 2, beta = 3;
    // 仅构造参数树. 内核在计算时从左到右读取 beta, C 和 alpha * acc.
    [[maybe_unused]] Output::Arguments args{{{beta}}, {}, {{{alpha}}, {}, {}}, {}};
    static_assert(sizeof(args) >= 2 * sizeof(float));
}
