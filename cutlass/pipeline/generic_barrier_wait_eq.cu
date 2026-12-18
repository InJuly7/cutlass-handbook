/* demo-meta
{
  "id": "cutlass.pipeline.generic_barrier_wait_eq",
  "learned": false,
  "title": "GenericBarrier::wait_eq - 等待全局计数等于指定编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenericBarrier::wait_eq": "等待指定计数等于目标值, 等待不改变计数."
  },
  "knowledge_points": [
    "两个 CTA 各用一个 warp. 生产者写入并发布计数, 消费者等待后核对, 重复等待不会递减计数."
  ],
  "prerequisites": [
    "cutlass.pipeline.generic_barrier_arrive_inc"
  ]
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using GenericBarrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;

__global__ void verify(int* buf, int* flag) {
    int lane = threadIdx.x;
    if (blockIdx.x == 0) {
        buf[lane] = 9 + 2 * lane;
        GenericBarrier::arrive_inc(flag, lane, 0);
    } else {
        GenericBarrier::wait_eq(flag, lane, 0);
        assert(buf[lane] == 9 + 2 * lane);
        GenericBarrier::wait_eq(flag, lane, 0, 1);
    }
}

int main() {
    int* buf;
    int* flag;
    auto result = cudaMalloc(&buf, 32 * sizeof(int));
    assert(result == cudaSuccess);
    result = cudaMallocManaged(&flag, sizeof(int));
    assert(result == cudaSuccess);
    *flag = GenericBarrier::INIT;
    verify<<<2, 32>>>(buf, flag);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess && *flag == 1);
    result = cudaFree(flag);
    assert(result == cudaSuccess);
    result = cudaFree(buf);
    assert(result == cudaSuccess);
}
