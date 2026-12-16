/* demo-meta
{
  "id": "cutlass.gemm.gemm_universal",
  "learned": false,
  "title": "device::GemmUniversal · 配置通用调用模式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device::GemmUniversal": "通过模式参数选择通用设备矩阵乘的调用方式"
  },
  "knowledge_points": [
    "kGemm 的第三个参数是拆分数. 设为 1 时不拆 K. 这里只查询工作区."
  ],
  "prerequisites": [
    "cutlass.gemm.run",
    "cutlass.layout.row_major",
    "cutlass.gemm.universal_mode"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/util/device_memory.h>

using Row = cutlass::layout::RowMajor;
using Gemm = cutlass::gemm::device::GemmUniversal<float, Row, float, Row, float, Row>;

int main() {
    float a[6]{}, b[12]{}, c[8]{}, d[8]{};
    Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
                         {2,4,3}, 1, {1.f,0.f}, a,b,c,d, 6,12,8,8, 3,4,4,4);
    auto bytes = Gemm::get_workspace_size(args);
    assert(bytes == 0);
}
