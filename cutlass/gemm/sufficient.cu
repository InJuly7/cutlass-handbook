/* demo-meta
{
  "id": "cutlass.gemm.sufficient",
  "learned": false,
  "title": "sufficient · 估计启动块数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sufficient": "根据问题集合估计所需线程块数"
  },
  "knowledge_points": [
    "为两组不同形状查询非零的线程块数. 具体数值还取决于设备."
  ],
  "prerequisites": [
    "cutlass.gemm.device_grouped"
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
    GemmCoord shapes[] = {{64,64,32}, {128,32,64}};
    int blocks = Group::sufficient(shapes, 2);
    assert(blocks > 0);
}
