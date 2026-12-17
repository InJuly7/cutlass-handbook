/* demo-meta
{
  "id": "cutlass.gemm.device_grouped_output_op",
  "learned": false,
  "title": "GemmGrouped::EpilogueOutputOp · 从设备接口取得输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmGrouped::EpilogueOutputOp": "从设备接口取得输出算子"
  },
  "knowledge_points": [
    "分组包装器经 BaseGrouped 转发内核的输出算子。比较取得的类型与配置分组内核时传入的类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.device_grouped",
    "cutlass.gemm.linear_combination"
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
    using Selected = GemmGrouped::EpilogueOutputOp;
    static_assert(std::is_same_v<Selected, End>);
}
