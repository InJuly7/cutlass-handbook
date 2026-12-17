/* demo-meta
{
  "id": "cutlass.gemm.universal_mode",
  "learned": false,
  "title": "GemmUniversalMode · 单次与批量调用模式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalMode": "控制设备算子如何解释问题数量和批次跨度."
  },
  "knowledge_points": [
    "kGemm 表示单次调用, kBatched 表示固定跨度的批量调用."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/gemm.h>

int main() {
    using Mode = cutlass::gemm::GemmUniversalMode;
    static_assert(Mode::kGemm != Mode::kBatched);
}
