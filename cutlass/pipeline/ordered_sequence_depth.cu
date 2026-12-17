/* demo-meta
{
  "id": "cutlass.pipeline.ordered_sequence_depth",
  "learned": false,
  "title": "SequenceDepth · 读取有序流水线的循环槽深度",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SequenceDepth": "读取有序流水线的循环槽深度"
  },
  "knowledge_points": [
    "同样分三个组交接时, 两种深度分别生成 2 与 4 个待轮转槽."
  ],
  "prerequisites": [
    "cutlass.pipeline.ordered_sequence_barrier"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Two = cutlass::OrderedSequenceBarrier<2, 3>;
    using Four = cutlass::OrderedSequenceBarrier<4, 3>;
    static_assert(Two::SequenceDepth == 2 && Four::SequenceDepth == 4);
}
