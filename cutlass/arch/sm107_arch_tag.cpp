/* demo-meta
{
  "id": "cutlass.arch.sm107_arch_tag",
  "learned": false,
  "title": "Sm107 · 标记 compute capability 10.7",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm107": "标记 compute capability 10.7"
  },
  "knowledge_points": [
    "从架构标签读取最低 compute capability 编码 107，用于内核或指令选择。"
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
    static_assert(cutlass::arch::Sm107::kMinComputeCapability == 107);
}
