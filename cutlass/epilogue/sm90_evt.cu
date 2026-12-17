/* demo-meta
{
  "id": "cutlass.epilogue.sm90_evt",
  "learned": false,
  "title": "Sm90EVT · 组装嵌套参数树",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90EVT": "把计算节点与输入子树组合成表达式"
  },
  "knowledge_points": [
    "依次绑定 beta、源矩阵和 alpha 乘累加值的子树. 检查参数对象能容纳两个标量."
  ],
  "prerequisites": [
    "cutlass.epilogue.scalar_broadcast",
    "cutlass.epilogue.acc_fetch",
    "cutlass.epilogue.src_fetch",
    "cutlass.epilogue.sm90_compute",
    "cutlass.epilogue.multiply_add"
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
