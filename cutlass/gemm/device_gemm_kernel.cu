/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_kernel",
  "learned": false,
  "title": "Gemm::GemmKernel · 读取经典 GEMM 实际选择的内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Gemm::GemmKernel": "读取经典 GEMM 实际选择的内核"
  },
  "knowledge_points": [
    "设备层的 FP32 SIMT 配置产生 float 累加的内核。检查内核的累加类型与设备配置一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

int main() {
    using Bound = Gemm::GemmKernel;
    static_assert(std::is_same_v<Bound::Mma::ElementC, float>);
}
