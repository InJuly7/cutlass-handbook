/* demo-meta
{
  "id": "cute.arch.fence_view_async_tmem_store",
  "learned": false,
  "title": "fence_view_async_tmem_store · 等待 TMEM 传输完成",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "fence_view_async_tmem_store": "在设备函数中等待调用线程已发出的 TMEM 存储完成再释放缓冲."
  },
  "knowledge_points": [
    "编译设备函数, 检查生成 tcgen05.wait::st.sync.aligned."
  ],
  "prerequisites": []
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ void wait_before_recycle() { cutlass::arch::fence_view_async_tmem_store(); }
