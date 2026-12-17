/* demo-meta
{
  "id": "cutlass.pipeline.global_barrier_wait_eq_reset",
  "learned": false,
  "title": "wait_eq_reset · 消费到达计数并清零",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "wait_eq_reset": "CUTLASS 通用 CTA 标志在达到期望计数时原子地消费该计数, 将标志复位为 0."
  },
  "knowledge_points": [
    "两个 CTA 交接两轮. 第一轮计数为 1, 第二轮计数为 2. 等待结束后两个标志都回到初始值."
  ],
  "prerequisites": [
    "cutlass.pipeline.global_barrier"
  ],
  "warp_reason": "两个 CTA 交接独立的到达计数, 每个 CTA 一个 warp."
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using Flag = cutlass::Barrier;

__global__ void exchange(Flag::T* flags) {
    int lane = threadIdx.x;
    for (int expected = 1; expected <= 2; ++expected) {
        if (blockIdx.x == 0) {
            Flag::arrive_inc(flags, lane, 0, expected);
            Flag::wait_eq_reset(flags, lane, 1, 1);
        } else {
            Flag::wait_eq_reset(flags, lane, 0, expected);
            Flag::arrive_inc(flags, lane, 1, 1);
        }
    }
}

int main() {
    Flag::T* flags;
    auto status = cudaMallocManaged(&flags, 2 * sizeof(Flag::T));
    assert(status == cudaSuccess);
    flags[0] = flags[1] = Flag::INIT;
    exchange<<<2, 32>>>(flags);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(flags[0] == Flag::INIT && flags[1] == Flag::INIT);
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
