/* demo-meta
{
  "id": "cute.arch.umma_arrive_multicast_no_elect",
  "learned": false,
  "title": "umma_arrive_multicast_no_elect · 提交单 CTA 的 UMMA 完成到达",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "umma_arrive_multicast_no_elect": "把一个 CTA 发出的 UMMA 完成信号多播到指定共享屏障。调用方负责选出唯一提交线程。"
  },
  "knowledge_points": [
    "设备函数生成 cta_group::1 多播提交指令，调用点内部无需再次选举发起线程。"
  ],
  "prerequisites": [
    "cute.arch.umma_arrive_multicast"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ void publish(uint64_t const* barrier, uint16_t mask) {
    cutlass::arch::umma_arrive_multicast_no_elect(barrier, mask);
}
