/* demo-meta
{
  "id": "cutlass.conv.implicit_conv",
  "learned": false,
  "title": "ImplicitGemmConvolution · 把卷积内核包装成设备调用接口",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ImplicitGemmConvolution": "接收内核类型并提供参数检查与设备端执行入口."
  },
  "knowledge_points": [
    "包装后保持 NHWC 输入和前向计算方向. 只验证类型."
  ],
  "prerequisites": [
    "cutlass.conv.default_fprop"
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
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
    static_assert(std::is_same_v<Op::LayoutA, NHWC>);
    static_assert(Op::kConvolutionalOperator == cutlass::conv::Operator::kFprop);
}
