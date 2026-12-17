/* demo-meta
{
  "id": "cutlass.gemm.default_gemm_grouped_per_group_scale",
  "learned": false,
  "title": "DefaultGemmGroupedPerGroupScale · 配置 Ada 按组缩放的分组 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmGroupedPerGroupScale": "按输入布局、累加精度、分块形状和调度模式选择分组内核配置."
  },
  "knowledge_points": [
    "固定 E4M3 输入及 BF16 输出, 核对省略调度参数等于设备端调度. 核对主机预计算对应另一个配置."
  ],
  "prerequisites": [
    "cutlass.gemm.default_gemm_grouped",
    "cutlass.gemm.group_schedule",
    "cutlass.arch.sm89_arch_tag",
    "cute.arch.float_e4m3",
    "cutlass.numeric.bf16"
  ],
  "cuda_arch": "sm_89"
}
*/
#include <type_traits>
#include <cutlass/gemm/kernel/default_gemm_grouped_per_group_scale.h>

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
    using DeviceSchedule = Factory<kernel::GroupScheduleMode::kDeviceOnly>;
    using HostSchedule = Factory<kernel::GroupScheduleMode::kHostPrecompute>;
    static_assert(sizeof(DefaultGemmGroupedPerGroupScale) > 0 && sizeof(HostSchedule) > 0);
    static_assert(std::is_same_v<DefaultGemmGroupedPerGroupScale, DeviceSchedule>);
    static_assert(!std::is_same_v<DefaultGemmGroupedPerGroupScale, HostSchedule>);
}
