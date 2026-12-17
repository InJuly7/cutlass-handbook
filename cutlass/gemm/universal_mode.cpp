/* demo-meta
{
  "id": "cutlass.gemm.universal_mode",
  "learned": false,
  "title": "GemmUniversalMode · 选择单次、批量或分组调用",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalMode": "控制设备算子如何解释问题数量和批次跨度."
  },
  "knowledge_points": [
    "kGemm 用于单问题, kBatched 用批次跨度, kArray 用指针数组, kGrouped 允许每组问题各自的形状, kGemmSplitKParallel 让 K 切片分别产生部分和并再归约."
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
    static_assert(Mode::kGemm != Mode::kGemmSplitKParallel);
    static_assert(Mode::kBatched != Mode::kArray);
    static_assert(Mode::kArray != Mode::kGrouped);
}
