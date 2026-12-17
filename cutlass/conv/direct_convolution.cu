/* demo-meta
{
  "id": "cutlass.conv.direct_convolution",
  "learned": false,
  "title": "DirectConvolution · 构造直接卷积的设备侧适配类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DirectConvolution": "构造直接卷积的设备侧适配类型"
  },
  "knowledge_points": [
    "将具体的深度卷积内核交给 DirectConvolution，核对适配层的内核类型保持一致。"
  ],
  "prerequisites": [
    "cutlass.conv.default_depthwise_direct_fprop",
    "cutlass.conv.depthwise_direct_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.iterator_algorithm",
    "cutlass.gemm.linear_combination",
    "cutlass.layout.matrix_shape",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.scale_type",
    "cutlass.arch.sm60_arch_tag",
    "cutlass.conv.tensor_nhwc",
    "cutlass.conv.tensor_nhwc_shape",
    "cutlass.conv.stride_support",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/device/direct_convolution.h>
#include <cutlass/conv/kernel/default_depthwise_fprop.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using NHWC = cutlass::layout::TensorNHWC;
using OutputTile = cutlass::conv::TensorNHWCShape<1,8,8,64>;
using FilterTile = cutlass::MatrixShape<3,3>;
using Block = cutlass::gemm::GemmShape<64,64,9>;
using Warp = cutlass::gemm::GemmShape<16,64,9>;
using Inst = cutlass::gemm::GemmShape<1,1,1>;
using Out = cutlass::epilogue::thread::LinearCombination<H,8,H,H,
    cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;
using Grid = cutlass::conv::threadblock::DepthwiseDirect2dConvIdentityThreadblockSwizzle<1,1,8,8>;
using Builder = cutlass::conv::kernel::DefaultDepthwiseDirect2dConvFprop<
    H,NHWC,H,NHWC,H,NHWC,H,cutlass::arch::OpClassSimt,cutlass::arch::Sm60,
    Block,OutputTile,FilterTile,Warp,Inst,Out,Grid,4,cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kFixedStrideDilation,cutlass::conv::StrideSupport::kFixed,
    cutlass::MatrixShape<1,1>,cutlass::MatrixShape<1,1>>;
using Kernel = typename Builder::Kernel;

int main() {
    using Conv = cutlass::conv::device::DirectConvolution<Kernel>;
    static_assert(std::is_same_v<typename Conv::UnderlyingKernel,Kernel>);
}
