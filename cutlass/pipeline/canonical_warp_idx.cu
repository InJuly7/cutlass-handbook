/* demo-meta
{
  "id": "cutlass.pipeline.canonical_warp_idx",
  "learned": false,
  "title": "canonical_warp_idx · 分支中读取块内的 warp 编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "warp_reason": "对照同一线程块的两个 warp, 验证分支中返回各自的编号.",
  "lesson": "primitive",
  "primitives": {
    "canonical_warp_idx": "按一维线程编号算 warp 编号, 无需 warp 内线程同时进入调用."
  },
  "knowledge_points": [
    "两个 warp 的指定 lane 分别进入分支并验证得到 0 或 1."
  ],
  "prerequisites": [
    "cutlass.pipeline.warp_idx"
  ]
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>

__global__ void probe() {
    int i = threadIdx.x;
    if (i == 3 || i == 49) {
        assert(cutlass::canonical_warp_idx() == (i == 3 ? 0 : 1));
    }
}

int main() {
    probe<<<1, 64>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
