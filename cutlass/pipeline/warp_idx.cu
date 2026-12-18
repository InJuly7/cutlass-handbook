/* demo-meta
{
  "id": "cutlass.pipeline.warp_idx",
  "learned": false,
  "title": "canonical_warp_idx_sync - 获得块内一致的 warp 编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "canonical_warp_idx_sync": "在一维线程块中, 让同一 warp 的线程得到相同的 warp 编号."
  },
  "knowledge_points": [
    "这里特意使用两个 warp, 检查跨过线程 31 后编号由 0 变为 1."
  ],
  "prerequisites": [
    "cutlass.pipeline.warp_size"
  ],
  "warp_reason": "需要两个 warp 才能比较编号 0 和 1."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

using namespace cute;

__global__ void probe() {
    int id = cutlass::canonical_warp_idx_sync();
    assert(id == threadIdx.x / cutlass::NumThreadsPerWarp);
}

int main() {
    probe<<<1, 64>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
