/* demo-meta
{
  "id": "cute.arch.fence_view_async_tmem_load",
  "learned": false,
  "title": "fence_view_async_tmem_load · 等待 TMEM 传输完成",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "compile_only": true,
  "lesson": "primitive",
  "primitives": {
    "fence_view_async_tmem_load": "在设备函数中等待调用线程已发出的 TMEM 加载再读取结果."
  },
  "knowledge_points": [
    "编译设备函数, 检查生成 tcgen05.wait::ld.sync.aligned."
  ],
  "prerequisites": []
}
*/
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

__device__ float wait_then_use(uint32_t value) { cutlass::arch::fence_view_async_tmem_load(); return __uint_as_float(value); }
