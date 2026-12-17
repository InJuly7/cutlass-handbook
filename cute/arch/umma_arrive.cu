/* demo-meta
{
  "id": "cute.arch.umma_arrive",
  "learned": false,
  "title": "umma_arrive · 把 UMMA 完成连接到屏障",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "umma_arrive": "为调用方已发出的 UMMA 操作登记完成到达. 调用方提供已初始化的共享屏障."
  },
  "knowledge_points": [
    "编译设备函数, 检查生成 tcgen05.commit.cta_group::1."
  ],
  "prerequisites": [
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ void publish(uint64_t* barrier) { cutlass::arch::umma_arrive(barrier); }
