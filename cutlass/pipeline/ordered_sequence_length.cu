/* demo-meta
{
  "id": "cutlass.pipeline.ordered_sequence_length",
  "learned": false,
  "title": "SequenceLength · 读取接力顺序中的组数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SequenceLength": "读取接力顺序中的组数"
  },
  "knowledge_points": [
    "保持槽深度为 2, 将接力组数从 2 改为 3. 组数变化由 SequenceLength 反映."
  ],
  "prerequisites": [
    "cutlass.pipeline.ordered_sequence_depth"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <utility>
#include <cutlass/pipeline/pipeline.hpp>

int main() {
    using Two = cutlass::OrderedSequenceBarrier<2, 2>;
    using Three = cutlass::OrderedSequenceBarrier<2, 3>;
    static_assert(Two::SequenceLength == 2 && Three::SequenceLength == 3);
    static_assert(Two::SequenceDepth == Three::SequenceDepth);
}
