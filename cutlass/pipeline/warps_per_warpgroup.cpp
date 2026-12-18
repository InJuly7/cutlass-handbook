/* demo-meta
{
  "id": "cutlass.pipeline.warps_per_warpgroup",
  "learned": false,
  "title": "NumWarpsPerWarpGroup - 读取 warpgroup 的 warp 数量",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "NumWarpsPerWarpGroup": "读取 warpgroup 的 warp 数量"
  },
  "knowledge_points": [
    "Hopper 一个 warpgroup 有 4 个 warp, 等于 128 个线程除以 32."
  ],
  "prerequisites": [
    "cutlass.pipeline.warp_size",
    "cutlass.pipeline.warpgroup_size"
  ]
}
*/
#include <cutlass/cutlass.h>
int main() {
    static_assert(cutlass::NumWarpsPerWarpGroup == 4);
    static_assert(cutlass::NumWarpsPerWarpGroup * cutlass::NumThreadsPerWarp == cutlass::NumThreadsPerWarpGroup);
}
