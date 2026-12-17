/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_stream_k",
  "learned": false,
  "title": "GemmUniversalStreamk · 为经典 GEMM 主循环接入 Stream-K 的分派和规约",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalStreamk": "为经典 GEMM 主循环接入 Stream-K 的分派和规约"
  },
  "knowledge_points": [
    "复用同一个 32×32 tile GEMM 的主循环与 epilogue，核对 Stream-K 内核的调度类型、warp 数和规约工作区容量。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.gemm.v2.threadblock_swizzle_stream_k",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cstdint>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/kernel/gemm_universal_streamk.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
using End = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Base = cutlass::gemm::kernel::DefaultGemm<Half, Row, 8, Half, Col, 8, float, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, Tile, Inst, End, Grid, 3, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;

using Mapping = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;
using StreamKernel = cutlass::gemm::kernel::GemmUniversalStreamk<Base::Mma, Base::Epilogue, Mapping>;

int main() {
    static_assert(std::is_same_v<StreamKernel::ThreadblockSwizzle, Mapping>);
    static_assert(StreamKernel::kThreadCount == 32 && StreamKernel::kStages == 3);
    static_assert(StreamKernel::kWorkspaceBytesPerBlock >= 32 * sizeof(StreamKernel::AccumulatorTile));
}
