/* demo-meta
{
  "id": "cutlass.conv.default_group_fprop",
  "learned": false,
  "title": "DefaultConv2dGroupFprop · 区分单组和多组的正向卷积内核",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultConv2dGroupFprop": "区分单组和多组的正向卷积内核"
  },
  "knowledge_points": [
    "用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Fprop 运算方向。检查单组和多组调度产生不同内核类型。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.iterator_algorithm",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.group_mode",
    "cutlass.conv.operator",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/kernel/default_conv2d_group_fprop.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Layout = cutlass::layout::TensorNHWC;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Out = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Kernel = typename cutlass::conv::kernel::DefaultConv2dGroupFprop<
    H,Layout,H,Layout,float,Layout,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,Block,Warp,Inst,Out,Grid,4,cutlass::arch::OpMultiplyAdd,
    cutlass::conv::GroupMode::kSingleGroup,cutlass::conv::IteratorAlgorithm::kAnalytic>::Kernel;
using Multiple = typename cutlass::conv::kernel::DefaultConv2dGroupFprop<
    H,Layout,H,Layout,float,Layout,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,Block,Warp,Inst,Out,Grid,4,cutlass::arch::OpMultiplyAdd,
    cutlass::conv::GroupMode::kMultipleGroup,cutlass::conv::IteratorAlgorithm::kAnalytic>::Kernel;

int main() {
    static_assert(Kernel::kConvolutionalOperator==cutlass::conv::Operator::kFprop);
    static_assert(!std::is_same_v<Kernel,Multiple>);
}
