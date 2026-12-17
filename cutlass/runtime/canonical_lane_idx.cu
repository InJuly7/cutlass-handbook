/* demo-meta
{
  "id": "cutlass.runtime.canonical_lane_idx",
  "learned": false,
  "title": "canonical_lane_idx · 取得 warp 内的 lane 编号",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "canonical_lane_idx": "返回执行线程的 warp 内编号，适合选择单 lane 发出命令."
  },
  "knowledge_points": [
    "一个 warp 中每个线程验证返回值，lane 0 单独写出观察值."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/cutlass.h>

__global__ void verify() {
    __shared__ int elected;
    int lane = cutlass::canonical_lane_idx();
    assert(lane == int(threadIdx.x));
    if (lane == 0) elected = 73;
    __syncwarp();
    assert(elected == 73);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
