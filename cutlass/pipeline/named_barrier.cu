/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier",
  "learned": false,
  "title": "NamedBarrier - 保存屏障编号与参与线程数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrier": "保存参与线程数和用户屏障编号, 以便后续同步操作重用."
  },
  "knowledge_points": [
    "用户屏障构造函数接受参与线程数和用户编号. 一个 warp 的线程数为 32, 用户编号从 0 开始."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using cutlass::arch::NamedBarrier;
    static_assert(std::is_constructible_v<NamedBarrier, unsigned, unsigned>);
    NamedBarrier barrier(blockDim.x, 0);
    assert(blockDim.x == 32);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
