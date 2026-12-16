/* demo-meta
{
  "id": "cutlass.gemm.sm80",
  "learned": false,
  "title": "Sm80 · 目标架构标签",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm80": "为模板选择最低计算能力, 不读取当前 GPU."
  },
  "knowledge_points": [
    "kMinComputeCapability 以主版本乘 10 加次版本表示."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/arch/arch.h>

int main() {
    static_assert(cutlass::arch::Sm80::kMinComputeCapability == 80);
}
