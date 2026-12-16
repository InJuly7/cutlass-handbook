/* demo-meta
{
  "id": "cutlass.epilogue.sm90_evt",
  "learned": false,
  "title": "Sm90EVT / Sm90ScalarBroadcast / Sm90AccFetch / Sm90SrcFetch · 区分表达式的输入来源",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "primitives": {
    "Sm90EVT": "把计算节点与输入子树组合成表达式",
    "Sm90ScalarBroadcast": "将一个标量作为各位置共用的输入",
    "Sm90AccFetch": "取得累加器值",
    "Sm90SrcFetch": "取得原输出矩阵的值"
  },
  "knowledge_points": [
    "Sm90AccFetch 与标量广播组成乘法子树",
    "Sm90SrcFetch 读取 C, 根节点按 beta,C,子树,操作参数的顺序初始化"
  ],
  "prerequisites": [
    "cute.algorithm.axpby",
    "cute.algorithm.gemm"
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
    [[maybe_unused]] Output::Arguments args{{{beta}}, {}, {{{alpha}}, {}, {}}, {}};
    static_assert(sizeof(args) >= 2 * sizeof(float));
}
