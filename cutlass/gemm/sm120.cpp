/* demo-meta
{
  "id": "cutlass.gemm.sm120",
  "learned": false,
  "title": "Sm120 · 为 Blackwell SM120 模板提供适用的共享内存上限",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm120": "为 Blackwell SM120 模板提供适用的共享内存上限。"
  },
  "knowledge_points": [
    "验证标签计算能力为 120，且 101376 字节的共享内存配额小于 SM100。",
    "直接读取 sm120_smem_capacity_bytes 时，与架构标签给出的共享内存配额相等。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100"
  ]
}
*/
#include <cutlass/arch/arch.h>

int main() {
    using Arch = cutlass::arch::Sm120;
    static_assert(Arch::kMinComputeCapability == 120);
    static_assert(Arch::kSharedMemoryCapacityBytes == 101376);
    static_assert(cutlass::arch::sm120_smem_capacity_bytes == Arch::kSharedMemoryCapacityBytes);
    static_assert(Arch::kSharedMemoryCapacityBytes < cutlass::arch::Sm100::kSharedMemoryCapacityBytes);
}
