/* demo-meta
{
  "id": "cutlass.pipeline.group_idx",
  "learned": false,
  "title": "canonical_warp_group_idx · 获得块内 warpgroup 编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "canonical_warp_group_idx": "按每组 128 个线程返回组号."
  },
  "knowledge_points": [
    "同一组的 4 个 warp 编号不同, 但组号均为 0."
  ],
  "prerequisites": [
    "cutlass.pipeline.warp_idx",
    "cutlass.pipeline.warpgroup_size"
  ],
  "warp_reason": "使用完整的 4 个 warp 验证它们共享一个组号."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

using namespace cute;

__global__ void probe() {
    int w = cutlass::canonical_warp_idx_sync();
    int g = cutlass::canonical_warp_group_idx();
    assert(g == 0 && w == threadIdx.x / 32);
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
