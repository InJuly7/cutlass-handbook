/* demo-meta
{
  "id": "cutlass.gemm.sm103",
  "learned": false,
  "title": "Sm103 · 用独立的 SM103 类型参与模板选择",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm103": "用独立的 SM103 类型参与模板选择。"
  },
  "knowledge_points": [
    "验证 SM103 的计算能力为 103，类型与 SM100 不同，共享内存和张量内存配额相同。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100"
  ]
}
*/
#include <cutlass/arch/arch.h>
#include <type_traits>

int main() {
    using Arch = cutlass::arch::Sm103;
    static_assert(Arch::kMinComputeCapability == 103);
    using Sm100 = cutlass::arch::Sm100;
    static_assert(!std::is_same_v<Arch, Sm100>);
    static_assert(Arch::kSharedMemoryCapacityBytes == Sm100::kSharedMemoryCapacityBytes);
    static_assert(Arch::kTmemCapacityColumns == Sm100::kTmemCapacityColumns);
}
