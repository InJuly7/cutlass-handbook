/* demo-meta
{
  "id": "cutlass.pipeline.warp_size",
  "learned": false,
  "title": "NumThreadsPerWarp · 一个 warp 的线程数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "NumThreadsPerWarp": "给出一个 warp 的固定线程数."
  },
  "knowledge_points": [
    "每线程持有 4 个元素时, 一个 warp 共持有 128 个元素."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

using namespace cute;

int main() {
    static_assert(cutlass::NumThreadsPerWarp == 32);
    static_assert(4 * cutlass::NumThreadsPerWarp == 128);
}
