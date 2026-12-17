/* demo-meta
{
  "id": "cutlass.conv.implicit_gemm_tensor_c_size",
  "learned": false,
  "title": "implicit_gemm_tensor_c_size · 按卷积方向确定 GEMM 输出大小",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "implicit_gemm_tensor_c_size": "依据卷积方向选择卷积输出、输入梯度或滤波器梯度的逻辑元素数."
  },
  "knowledge_points": [
    "同一卷积问题分别验证 Fprop 的 NPQK、Dgrad 的 NHWC 与 Wgrad 的 KRSC 元素数."
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.conv.operator"
  ]
}
*/
#include <cassert>
#include <cutlass/conv/conv2d_problem_size.h>

int main() {
    using Op = cutlass::conv::Operator;
    cutlass::conv::Conv2dProblemSize problem({2, 5, 5, 4}, {7, 3, 3, 4},
                                           {0, 0, 0, 0}, {1, 1}, {1, 1}, {2, 3, 3, 7});
    using cutlass::conv::implicit_gemm_tensor_c_size;
    assert(implicit_gemm_tensor_c_size(Op::kFprop, problem) == 2 * 3 * 3 * 7);
    assert(implicit_gemm_tensor_c_size(Op::kDgrad, problem) == 2 * 5 * 5 * 4);
    assert(implicit_gemm_tensor_c_size(Op::kWgrad, problem) == 7 * 3 * 3 * 4);
}
