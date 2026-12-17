/* demo-meta
{
  "id": "cutlass.arch.sm89_arch_tag",
  "learned": false,
  "title": "Sm89 · 标记 compute capability 8.9",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm89": "标记 compute capability 8.9"
  },
  "knowledge_points": [
    "从架构标签读取最低 compute capability 编码 89，用于内核或指令选择。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>

using namespace cute;

int main() {
    static_assert(cutlass::arch::Sm89::kMinComputeCapability == 89);
}
