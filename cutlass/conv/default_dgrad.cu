/* demo-meta
{
  "id": "cutlass.conv.default_dgrad",
  "learned": false,
  "title": "DefaultConv2dDgrad · 为有步幅的二维输入梯度选择卷积内核",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultConv2dDgrad": "为有步幅的二维输入梯度选择卷积内核"
  },
  "knowledge_points": [
    "用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Dgrad 运算方向。令步幅支持为 kStrided，并使用对应的 CTA 映射。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.iterator_algorithm",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.conv.strided_dgrad_swizzle",
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.operator",
    "cutlass.conv.stride_support",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/kernel/default_conv2d_dgrad.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Layout = cutlass::layout::TensorNHWC;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Out = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Grid = cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<>;
using Kernel = typename cutlass::conv::kernel::DefaultConv2dDgrad<
    H,Layout,H,Layout,float,Layout,float,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,Block,Warp,Inst,Out,Grid,4,cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized,cutlass::conv::StrideSupport::kStrided>::Kernel;

int main() {
    static_assert(Kernel::kConvolutionalOperator==cutlass::conv::Operator::kDgrad);
    static_assert(Kernel::kIteratorAlgorithm==cutlass::conv::IteratorAlgorithm::kOptimized);
}
