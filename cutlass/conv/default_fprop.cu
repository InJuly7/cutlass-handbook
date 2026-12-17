/* demo-meta
{
  "id": "cutlass.conv.default_fprop",
  "learned": false,
  "title": "DefaultConv2dFprop · 生成前向卷积的内核类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultConv2dFprop": "由张量布局、目标架构、各层块形状和迭代策略选择前向卷积内核."
  },
  "knowledge_points": [
    "核对所选内核为前向, 使用解析迭代器."
  ],
  "prerequisites": [
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.operator",
    "cutlass.conv.iterator_algorithm",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.linear_combination"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/conv/kernel/default_conv2d_fprop.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using namespace cute;

using NHWC = cutlass::layout::TensorNHWC;
using Block = cutlass::gemm::GemmShape<64,64,32>;
using Warp = cutlass::gemm::GemmShape<32,32,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Out = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using H = cutlass::half_t;
using Kernel = cutlass::conv::kernel::DefaultConv2dFprop<
    H, NHWC, H, NHWC, float, NHWC, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, Block, Warp, Inst, Out, Grid, 2,
    cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kAnalytic>::Kernel;

int main() {
    static_assert(Kernel::kConvolutionalOperator == cutlass::conv::Operator::kFprop);
    static_assert(Kernel::kIteratorAlgorithm == cutlass::conv::IteratorAlgorithm::kAnalytic);
}
