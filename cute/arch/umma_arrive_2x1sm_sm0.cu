/* demo-meta
{
  "id": "cute.arch.umma_arrive_2x1sm_sm0",
  "learned": false,
  "title": "umma_arrive_2x1SM_sm0 · 向双 CTA 组的偶数 rank 屏障报到",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "umma_arrive_2x1SM_sm0": "把对共享屏障的到达通知定向到协作 CTA 对的第一个成员。"
  },
  "knowledge_points": [
    "设备函数清除 peer 地址位并生成 mbarrier.arrive，消费者可借此通知第一个 CTA 回收阶段。"
  ],
  "prerequisites": [
    "cute.arch.umma_arrive_multicast_2x1sm"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ void publish(uint64_t const* barrier) {
    cutlass::arch::umma_arrive_2x1SM_sm0(barrier);
}
