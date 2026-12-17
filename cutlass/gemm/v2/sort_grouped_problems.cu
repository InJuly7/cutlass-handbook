/* demo-meta
{
  "id": "cutlass.gemm.v2.sort_grouped_problems",
  "learned": false,
  "title": "sort_problems · 按 K 降序稳定重排分组尺寸和所有配套数组",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sort_problems": "按 K 降序稳定重排分组尺寸和所有配套数组"
  },
  "knowledge_points": [
    "四个问题中有两个相同 K。逐项核对稳定顺序、四个 leading dimension 和四个偏移数组。"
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
    cutlass::gemm::GemmCoord problems[4]{{32, 16, 32}, {40, 24, 80}, {48, 32, 80}, {56, 40, 16}};
    int64_t arrays[8][4]{};
    for (int field = 0; field < 8; ++field)
        for (int group = 0; group < 4; ++group) arrays[field][group] = 100 * field + group;
    Device::sort_problems(4, problems, arrays[0], arrays[1], arrays[2], arrays[3],
                          arrays[4], arrays[5], arrays[6], arrays[7]);
    int expected[4]{1, 2, 0, 3};
    for (int group = 0; group < 4; ++group) {
        assert(problems[group].m() == 32 + 8 * expected[group]);
        for (int field = 0; field < 8; ++field)
            assert(arrays[field][group] == 100 * field + expected[group]);
    }
}
