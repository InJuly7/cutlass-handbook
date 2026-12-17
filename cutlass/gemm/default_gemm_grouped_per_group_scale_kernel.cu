/* demo-meta
{
  "id": "cutlass.gemm.default_gemm_grouped_per_group_scale_kernel",
  "learned": false,
  "title": "DefaultGemmGroupedPerGroupScale::GemmKernel · 取得 Ada 按组缩放内核类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmGroupedPerGroupScale::GemmKernel": "取得可交给分组 GEMM 设备包装器的内核类型."
  },
  "knowledge_points": [
    "从设备实时调度和主机预计算两种配置取出内核, 核对类型不同且设备包装器保留各自的内核."
  ],
  "prerequisites": [
    "cutlass.gemm.default_gemm_grouped_per_group_scale",
    "cutlass.gemm.device_grouped_gemm_kernel"
  ],
  "cuda_arch": "sm_89"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/default_gemm_grouped_per_group_scale.h>
#include <cutlass/gemm/device/gemm_grouped.h>

using namespace cutlass;
using namespace cutlass::gemm;
using Fp8 = float_e4m3_t;
using Bf16 = bfloat16_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using Output = epilogue::thread::LinearCombination<Bf16, 8, float, float>;
template<kernel::GroupScheduleMode... Schedule>
using Factory = kernel::DefaultGemmGroupedPerGroupScale<
    Fp8, Row, ComplexTransform::kNone, 16, Fp8, Col, ComplexTransform::kNone, 16, Bf16, Row,
    float, arch::OpClassTensorOp, arch::Sm89, GemmShape<64, 128, 64>, GemmShape<64, 32, 64>,
    GemmShape<16, 8, 32>, Output, threadblock::GemmBatchedIdentityThreadblockSwizzle, 4, Schedule...>;

int main() {
    using DefaultGemmGroupedPerGroupScale = Factory<>;
    using DeviceKernel = DefaultGemmGroupedPerGroupScale::GemmKernel;
    using HostKernel = Factory<kernel::GroupScheduleMode::kHostPrecompute>::GemmKernel;
    static_assert(!std::is_same_v<DeviceKernel, HostKernel>);
    static_assert(std::is_same_v<typename device::GemmGrouped<DeviceKernel>::GemmKernel, DeviceKernel>);
    static_assert(std::is_same_v<typename device::GemmGrouped<HostKernel>::GemmKernel, HostKernel>);
}
