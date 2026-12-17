/* demo-meta
{
  "id": "cutlass.conv.split_k_mode",
  "learned": false,
  "title": "cutlass::conv::SplitKMode · 选择卷积分割 K 的写回方式",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::SplitKMode": "串行模式依靠 semaphore 协调分片写回. 并行模式保存每个分片的局部累加结果, 供后续归约."
  },
  "knowledge_points": [
    "同一个两片卷积问题分别查询 workspace. 串行模式只需一个 semaphore, 并行模式保存两份输出累加器."
  ],
  "prerequisites": [
    "cutlass.conv.implicit_conv",
    "cutlass.gemm.get_workspace_size",
    "cutlass.conv.mode"
  ],
  "cuda_arch": "sm_90a"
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
    using Split = cutlass::conv::SplitKMode;
    typename Op::Arguments args{};
    args.problem_size = {1, 1, 1, 64, 32, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1,
                         cutlass::conv::Mode::kCrossCorrelation, 2};
    args.split_k_mode = Split::kSerial;
    auto serial_bytes = Op::get_workspace_size(args);
    args.split_k_mode = Split::kParallel;
    auto parallel_bytes = Op::get_workspace_size(args);
    assert(serial_bytes == sizeof(int));
    assert(parallel_bytes == 2 * 32 * sizeof(float));
}
