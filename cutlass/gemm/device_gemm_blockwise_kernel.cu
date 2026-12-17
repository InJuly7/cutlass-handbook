/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_blockwise_kernel",
  "learned": false,
  "title": "GemmBlockwise::GemmKernel · 读取设备包装器选定的内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmBlockwise::GemmKernel": "公开设备包装器选择的内核类型."
  },
  "knowledge_points": [
    "从 Ada 块缩放设备包装器取得内核，读取内核在启动前需要的共享存储字节数。"
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm_blockwise",
    "cutlass.gemm.device_gemm_kernel"
  ],
  "cuda_arch": "sm_89"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/device/gemm_blockwise.h>

using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using GemmBlockwise = cutlass::gemm::device::GemmBlockwise<
    Fp8, Row, Fp8, Column, Bf16, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 128>,
    cutlass::gemm::GemmShape<16, 8, 32>, float, Row, 128>;

int main() {
    using Bound = GemmBlockwise::GemmKernel;
    constexpr auto shared_bytes = sizeof(typename Bound::SharedStorage);
    static_assert(shared_bytes > 0);
}
