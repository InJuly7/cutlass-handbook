/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_universal_kernel",
  "learned": false,
  "title": "GemmUniversal::GemmKernel · 从经典通用 GEMM 取得内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::GemmKernel": "从经典通用 GEMM 取得内核"
  },
  "knowledge_points": [
    "用设备层公开的 kernel 类型检查其内部参数可构造，设备 Arguments 与内核 Arguments 为同一类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_universal",
    "cutlass.gemm.gemm_universal_arguments"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/util/device_memory.h>

using Row = cutlass::layout::RowMajor;
using GemmUniversal = cutlass::gemm::device::GemmUniversal<float, Row, float, Row, float, Row>;

int main() {
    using Bound = GemmUniversal::GemmKernel;
    static_assert(std::is_same_v<Bound::Arguments, GemmUniversal::Arguments>);
}
