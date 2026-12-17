/* demo-meta
{
  "id": "cutlass.gemm.device_grouped_gemm_kernel",
  "learned": false,
  "title": "GemmGrouped::GemmKernel · 读取分组设备接口包装的内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmGrouped::GemmKernel": "读取分组设备接口包装的内核"
  },
  "knowledge_points": [
    "分组设备接口原样转发内核实参。检查由 DefaultGemmGrouped 生成的内核与设备公开的类型相同。"
  ],
  "prerequisites": [
    "cutlass.gemm.device_grouped"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <new>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/util/device_memory.h>

using namespace cutlass;
using namespace cutlass::gemm;
using H = half_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using End = epilogue::thread::LinearCombination<H, 8, float, float>;
using GroupKernel = kernel::DefaultGemmGrouped<
    H, Row, ComplexTransform::kNone, 8, H, Col, ComplexTransform::kNone, 8,
    H, Row, float, arch::OpClassTensorOp, arch::Sm80,
    GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,8,16>,
    End, threadblock::GemmBatchedIdentityThreadblockSwizzle, 3,
    kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using GemmGrouped = device::GemmGrouped<GroupKernel>;

int main() {
    using Bound = GemmGrouped::GemmKernel;
    static_assert(std::is_same_v<Bound, GroupKernel>);
}
