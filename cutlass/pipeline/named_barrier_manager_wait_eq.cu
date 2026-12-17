/* demo-meta
{
  "id": "cutlass.pipeline.named_barrier_manager_wait_eq",
  "learned": false,
  "title": "NamedBarrierManager::wait_eq · 按运行期编号选择命名屏障",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NamedBarrierManager::wait_eq": "按运行期编号选择命名屏障"
  },
  "knowledge_points": [
    "每次由一个 warp 用运行期编号选择两个屏障之一。分别等待计数 3 和 5，核对两组读值及等待后的计数。"
  ],
  "prerequisites": [
    "cutlass.pipeline.named_barrier_manager"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using NamedBarrierManager = cutlass::NamedBarrierManager<32, 1, 2>;

__global__ void check(int* flags, int* results, unsigned slot) {
    int lane = threadIdx.x;
    int expected = slot == 0 ? 3 : 5;
    NamedBarrierManager::wait_eq(slot, flags, lane, slot, expected);
    results[slot * 32 + lane] = flags[slot];
}

int main() {
    int* flags;
    int* results;
    auto status = cudaMallocManaged(&flags, 2 * sizeof(int));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&results, 64 * sizeof(int));
    assert(status == cudaSuccess);
    flags[0] = 3;
    flags[1] = 5;
    for (unsigned slot = 0; slot < 2; ++slot) check<<<1, 32>>>(flags, results, slot);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(flags[0] == 3 && flags[1] == 5);
    for (int lane = 0; lane < 32; ++lane) {
        assert(results[lane] == 3 && results[lane + 32] == 5);
    }
    status = cudaFree(results);
    assert(status == cudaSuccess);
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
