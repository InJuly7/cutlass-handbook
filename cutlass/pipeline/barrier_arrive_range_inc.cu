/* demo-meta
{
  "id": "cutlass.pipeline.barrier_arrive_range_inc",
  "learned": false,
  "title": "arrive_range_inc · 由多个线程分别更新一段到达计数",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "arrive_range_inc": "同步参与线程后，选中的每个线程增加一个不同的全局标记。"
  },
  "knowledge_points": [
    "单 warp 更新起始位置为 3 的四个标记，每个增加 2，范围之外保留原值。"
  ],
  "prerequisites": [
    "cutlass.pipeline.global_barrier"
  ]
}
*/
#include <cassert>
#include <cutlass/barrier.h>

__global__ void signal(int* flags) {
    cutlass::Barrier::arrive_range_inc(flags, threadIdx.x, 3, 4, 2);
}

int main() {
    int* flags;
    auto status = cudaMallocManaged(&flags, 9 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 9; ++i) {
        flags[i] = 5;
    }
    signal<<<1, 32>>>(flags);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 9; ++i) {
        assert(flags[i] == (i >= 3 && i < 7 ? 7 : 5));
    }
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
