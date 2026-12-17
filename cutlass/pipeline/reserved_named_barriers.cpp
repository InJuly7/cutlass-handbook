/* demo-meta
{
  "id": "cutlass.pipeline.reserved_named_barriers",
  "learned": false,
  "title": "ReservedNamedBarriers · 区分库保留编号与用户屏障编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ReservedNamedBarriers": "枚举列出 CUTLASS 各子系统使用的命名屏障以及用户编号的起点."
  },
  "knowledge_points": [
    "核对 TMEM 分配和尾处理选择不同保留编号, 两者都在用户起点之前."
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

int main() {
    using B = cutlass::arch::ReservedNamedBarriers;
    static_assert(B::TmemAllocBarrier != B::EpilogueBarrier);
    static_assert(int(B::TmemAllocBarrier) < int(B::FirstUserBarrier));
    static_assert(int(B::EpilogueBarrier) < int(B::FirstUserBarrier));
}
