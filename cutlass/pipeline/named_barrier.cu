/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier",
  "learned": false,
  "title": "NamedBarrier · 按编号同步指定数量的线程",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrier": "sync 接受参与线程数和屏障编号. 同一组线程使用相同的编号和计数."
  },
  "knowledge_points": [
    "32 个线程各写一格, 同步后读取相邻线程写入的值."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    __shared__ int buf[32];
    int i = threadIdx.x;
    buf[i] = 2 * i;
    cutlass::arch::NamedBarrier::sync(32, 0);
    assert(buf[i ^ 1] == 2 * (i ^ 1));
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
