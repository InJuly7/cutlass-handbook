/* demo-meta
{
  "id": "cutlass.gemm.default_gemm_grouped",
  "learned": false,
  "title": "DefaultGemmGrouped · 选择分组内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmGrouped": "从模板配置得到分组计算的内核类型"
  },
  "knowledge_points": [
    "通过 GemmKernel 取得设备调度的分组内核类型."
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.gemm.group_schedule",
    "cutlass.gemm.batched_swizzle",
    "cutlass.gemm.complex_transform",
    "cutlass.gemm.sm80",
    "cutlass.gemm.tensor_op"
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

int main() {
    static_assert(sizeof(GroupKernel::SharedStorage) > 0);
}
