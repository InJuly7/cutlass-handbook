/* demo-meta
{
  "id": "cutlass.gemm.sm100",
  "learned": false,
  "title": "Sm100 · 为 Blackwell 数据中心模板提供 SM100 资源上限",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100": "为 Blackwell 数据中心模板提供 SM100 资源上限。"
  },
  "knowledge_points": [
    "验证标签计算能力为 100，并读取共享内存字节数与张量内存列数。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/arch/arch.h>

int main() {
    using Arch = cutlass::arch::Sm100;
    static_assert(Arch::kMinComputeCapability == 100);
    static_assert(Arch::kSharedMemoryCapacityBytes == 232448);
    static_assert(Arch::kTmemCapacityColumns == 512);
}
