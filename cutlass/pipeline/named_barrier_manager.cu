/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier_manager",
  "learned": false,
  "title": "NamedBarrierManager · 协调一次到达计数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrierManager": "为一组线程管理具名屏障和全局内存中的计数存储. 可递增某个标志并等待它等于期望值."
  },
  "knowledge_points": [
    "一个 warp 共同递增标志 3 次, 每轮结束时计数增加 1."
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/barrier.h>

using namespace cute;

__global__ void probe(int* flags) {
    using Manager = cutlass::NamedBarrierManager<32, 0, 1>;
    for (int expected = 1; expected <= 3; ++expected) {
        Manager::arrive_inc(0, flags, threadIdx.x, 0, 1);
        Manager::wait_eq(0, flags, threadIdx.x, 0, expected);
        __syncwarp();
    }
}

int main() {
    int* flags = nullptr;
    auto status = cudaMallocManaged(&flags, sizeof(int));
    assert(status == cudaSuccess);
    *flags = 0;
    probe<<<1, 32>>>(flags);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(*flags == 3);
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
