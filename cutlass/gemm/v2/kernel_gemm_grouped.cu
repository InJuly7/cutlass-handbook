/* demo-meta
{
  "id": "cutlass.gemm.v2.kernel_gemm_grouped",
  "learned": false,
  "title": "kernel::GemmGrouped · 把 GEMM 主循环、尾处理和问题访客组装成分组内核",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "kernel::GemmGrouped": "把 GEMM 主循环、尾处理和问题访客组装成分组内核"
  },
  "knowledge_points": [
    "显式组装设备端调度的 GEMM kernel，核对默认构建器的类型和参数中的问题数。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.default_gemm_grouped",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.group_schedule",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cstdint>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using End = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Mapping = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Mode = cutlass::gemm::kernel::GroupScheduleMode;
using Configure = cutlass::gemm::kernel::DefaultGemmGrouped<
    Half, Row, cutlass::ComplexTransform::kNone, 8, Half, Col, cutlass::ComplexTransform::kNone, 8,
    float, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Tile, Tile, Inst, End, Mapping, 3, Mode::kDeviceOnly, cutlass::arch::OpMultiplyAdd>;
using Kernel = Configure::GemmKernel;

int main() {
    using Grouped = cutlass::gemm::kernel::GemmGrouped<
        typename Kernel::Mma, typename Kernel::Epilogue, Mapping, Mode::kDeviceOnly>;
    static_assert(std::is_same_v<Grouped, Kernel>);
    static_assert(!Grouped::ProblemVisitor::kRequiresPrecomputation);
    Grouped::Arguments args;
    args.problem_count = 3;
    args.threadblock_count = 2;
    assert(args.problem_count == 3 && args.threadblock_count == 2);
}
