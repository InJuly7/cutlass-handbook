/* demo-meta
{
  "id": "cute.arch.umma_arrive_multicast_2x1sm_no_elect",
  "learned": false,
  "title": "umma_arrive_multicast_2x1SM_no_elect · 提交双 CTA 的 UMMA 完成到达",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "umma_arrive_multicast_2x1SM_no_elect": "向指定掩码中的屏障提交双 CTA 乘加的完成信号。调用方负责选出唯一提交线程。"
  },
  "knowledge_points": [
    "设备函数生成 cta_group::2 多播提交指令，保留调用方提供的 CTA 掩码。"
  ],
  "prerequisites": [
    "cute.arch.umma_arrive_multicast_2x1sm"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ void publish(uint64_t const* barrier, uint16_t mask) {
    cutlass::arch::umma_arrive_multicast_2x1SM_no_elect(barrier, mask);
}
