/* demo-meta
{
  "id": "cutlass.gemm.device_grouped",
  "learned": false,
  "title": "device::GemmGrouped · 为分组内核提供主机接口",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device::GemmGrouped": "包装分组内核, 允许各组使用独立的矩阵形状和指针"
  },
  "knowledge_points": [
    "检查主机接口提供了打包多组参数的类型."
  ],
  "prerequisites": [
    "cutlass.gemm.default_gemm_grouped",
    "cutlass.gemm.gemm_universal"
  ]
}
*/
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
using Group = device::GemmGrouped<GroupKernel>;

int main() {
    static_assert(sizeof(Group::Arguments) > 0);
}
