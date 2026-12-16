/* demo-meta
{
  "id": "cutlass.gemm.sm75",
  "learned": false,
  "title": "Sm75 · 标记 Turing 架构",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm75": "作为模板架构标签, 标识计算能力 7.5."
  },
  "knowledge_points": [
    "检查架构标签中的数字编码."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>

using namespace cute;

int main() {
    static_assert(cutlass::arch::Sm75::kMinComputeCapability == 75);
}
