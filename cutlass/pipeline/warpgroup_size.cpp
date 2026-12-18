/* demo-meta
{
  "id": "cutlass.pipeline.warpgroup_size",
  "learned": false,
  "title": "NumThreadsPerWarpGroup - 一个 warpgroup 的线程数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "NumThreadsPerWarpGroup": "给出 Hopper 矩阵指令的协作组大小."
  },
  "knowledge_points": [
    "128 个线程组成 4 个 warp."
  ],
  "prerequisites": [
    "cutlass.pipeline.warp_size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

using namespace cute;

int main() {
    static_assert(cutlass::NumThreadsPerWarpGroup == 128);
    static_assert(cutlass::NumThreadsPerWarpGroup / cutlass::NumThreadsPerWarp == 4);
}
