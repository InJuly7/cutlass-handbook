/* demo-meta
{
  "id": "cutlass.runtime.arch_lane_id",
  "learned": false,
  "title": "cutlass::arch::LaneId · 读取 warp 内的硬件 lane 编号",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::LaneId": "读取 laneid 寄存器，返回当前线程在 warp 内的编号."
  },
  "knowledge_points": [
    "一个 warp 中每个线程核对硬件 lane 编号，由 lane 0 写出 warp 共用的值."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/arch/arch.h>

__global__ void verify() {
    __shared__ int elected;
    int lane = cutlass::arch::LaneId();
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
