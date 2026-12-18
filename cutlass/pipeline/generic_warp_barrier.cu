/* demo-meta
{
  "id": "cutlass.pipeline.generic_warp_barrier",
  "learned": false,
  "title": "GenericBarrier · 选择 warp 内同步策略传递全局标志",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenericBarrier": "全局标志的原子发布与读取保持不变. Sync 策略指定 CTA 内由哪些线程同步."
  },
  "knowledge_points": [
    "两个 CTA 各用一个 warp. 生产 warp 写入后发布标志, 消费 warp 等待并逐项核对."
  ],
  "prerequisites": [
    "cutlass.pipeline.global_barrier"
  ]
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using Flag = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;

__global__ void verify(int* buf, int* flag) {
    int lane = threadIdx.x;
    if (blockIdx.x == 0) {
        buf[lane] = 9 + 2 * lane;
        Flag::arrive_inc(flag, lane, 0);
    } else {
        Flag::wait_eq(flag, lane, 0);
        assert(buf[lane] == 9 + 2 * lane);
    }
}

int main() {
    int* buf;
    int* flag;
    auto result = cudaMalloc(&buf, 32 * sizeof(int));
    assert(result == cudaSuccess);
    result = cudaMallocManaged(&flag, sizeof(int));
    assert(result == cudaSuccess);
    *flag = Flag::INIT;
    verify<<<2, 32>>>(buf, flag);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess && *flag == 1);
    result = cudaFree(flag);
    assert(result == cudaSuccess);
    result = cudaFree(buf);
    assert(result == cudaSuccess);
}
