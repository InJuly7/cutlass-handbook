/* demo-meta
{
  "id": "cute.arch.transaction_barrier",
  "learned": false,
  "title": "ClusterTransactionBarrier - 到达计数和事务字节数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterTransactionBarrier": "继承普通屏障的到达计数与相位, 额外跟踪异步事务的字节数."
  },
  "knowledge_points": [
    "事务屏障继承 ClusterBarrier 的初始化, 到达与等待接口, 占用同样的共享存储. 使用继承接口完成一轮普通到达."
  ],
  "prerequisites": [
    "cute.arch.cluster_barrier_wait"
  ]
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>
#include <type_traits>

__global__ void probe() {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    static_assert(std::is_base_of_v<cutlass::arch::ClusterBarrier, Barrier>);
    static_assert(sizeof(Barrier) == sizeof(uint64_t));
    __shared__ uint64_t flag;
    if (threadIdx.x == 0) {
        Barrier::init(&flag, 32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();
    Barrier::arrive(&flag);
    Barrier::wait(&flag, 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
