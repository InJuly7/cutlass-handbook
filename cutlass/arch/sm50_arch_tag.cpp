/* demo-meta
{
  "id": "cutlass.arch.sm50_arch_tag",
  "learned": false,
  "title": "Sm50 · 标记 compute capability 5.0",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm50": "用架构类型标记经典模板的最低 compute capability。"
  },
  "knowledge_points": [
    "在编译期核对该标签的最低 compute capability 是 50。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/arch/arch.h>

int main() {
    static_assert(cutlass::arch::Sm50::kMinComputeCapability == 50);
}
