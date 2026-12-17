/* demo-meta
{
  "id": "cutlass.conv.implicit_gemm_conv_fusion",
  "learned": false,
  "title": "ImplicitGemmConvolutionFusion · 包装带主循环融合的卷积设备接口",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ImplicitGemmConvolutionFusion": "包装带主循环融合的卷积设备接口"
  },
  "knowledge_points": [
    "由滤波器梯度卷积内核构造设备适配层。核对适配层报告的运算方向及内核 Arguments 类型。"
  ],
  "prerequisites": [
    "cutlass.conv.default_wgrad_fusion",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.iterator_algorithm",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.operator",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/conv/conv2d_problem_size.h>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/device/implicit_gemm_convolution_fusion.h>
#include <cutlass/conv/kernel/default_conv2d_wgrad_fusion.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Layout = cutlass::layout::TensorNHWC;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Out = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Kernel = typename cutlass::conv::kernel::DefaultConv2dWgradFusion<
    H,Layout,H,Layout,H,cutlass::layout::RowMajor,float,Layout,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,Block,Warp,Inst,Out,Grid,4,cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;

int main() {
    using Conv = cutlass::conv::device::ImplicitGemmConvolutionFusion<Kernel>;
    static_assert(Conv::kConvolutionalOperator==cutlass::conv::Operator::kWgrad);
    static_assert(std::is_same_v<typename Conv::Arguments,typename Kernel::Arguments>);
}
