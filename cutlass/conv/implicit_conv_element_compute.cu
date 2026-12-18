/* demo-meta
{
  "id": "cutlass.conv.implicit_conv_element_compute",
  "learned": false,
  "title": "ImplicitGemmConvolution::ElementCompute · 读取前向卷积的尾处理计算类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ImplicitGemmConvolution::ElementCompute": "设备卷积包装器转发内核的尾处理计算类型."
  },
  "knowledge_points": [
    "固定卷积输入和输出格式, 分别选择 FP16 和 FP32 尾处理计算, 验证设备包装器暴露对应类型."
  ],
  "prerequisites": [
    "cutlass.conv.implicit_conv",
    "cutlass.epilogue.linear_relu_element_compute"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/kernel/default_conv2d_fprop.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/epilogue/thread/linear_combination_relu.h>

using NHWC = cutlass::layout::TensorNHWC;
using Block = cutlass::gemm::GemmShape<64,64,32>;
using Warp = cutlass::gemm::GemmShape<32,32,32>;
using Instr = cutlass::gemm::GemmShape<16,8,16>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using F16 = cutlass::half_t;

template<class Compute>
using Out = cutlass::epilogue::thread::LinearCombinationRelu<F16, 8, float, Compute>;

template<class Compute>
using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
    F16, NHWC, F16, NHWC, F16, NHWC, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, Block, Warp, Instr, Out<Compute>, Grid, 2,
    cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kAnalytic>::Kernel;

template<class Compute>
using Device = cutlass::conv::device::ImplicitGemmConvolution<Kernel<Compute>>;

int main() {
    using ImplicitGemmConvolution = Device<F16>;
    static_assert(std::is_same_v<ImplicitGemmConvolution::ElementCompute, F16>);
    static_assert(std::is_same_v<Device<float>::ElementCompute, float>);
}
