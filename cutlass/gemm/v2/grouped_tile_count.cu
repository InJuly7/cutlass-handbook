/* demo-meta
{
  "id": "cutlass.gemm.v2.grouped_tile_count",
  "learned": false,
  "title": "group_tile_count · 在主机镜像上计算整组 GEMM 的输出 tile 数",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "group_tile_count": "在主机镜像上计算整组 GEMM 的输出 tile 数"
  },
  "knowledge_points": [
    "核对非整除形状和 K 无关的 tile 数。缺少主机尺寸数组时返回 -1。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.default_gemm_grouped",
    "cutlass.layout.gemm_coord",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.group_schedule",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.gemm.device_grouped",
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
    using Device = cutlass::gemm::device::GemmGrouped<Kernel>;
    cutlass::gemm::GemmCoord problems[]{{32, 17, 64}, {65, 32, 80}, {33, 33, 16}};
    Device::Arguments args;
    args.problem_count = 3;
    args.host_problem_sizes = problems;
    assert(Device::group_tile_count(args) == 8);
    args.host_problem_sizes = nullptr;
    assert(Device::group_tile_count(args) == -1);
}
