/* demo-meta
{
  "id": "cutlass.arch.sm70_arch_tag",
  "learned": false,
  "title": "Sm70 · 标记 compute capability 7.0",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm70": "标记 compute capability 7.0"
  },
  "knowledge_points": [
    "从架构标签读取最低 compute capability 编码 70，用于内核或指令选择。"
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
    static_assert(cutlass::arch::Sm70::kMinComputeCapability == 70);
}
