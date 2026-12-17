/* demo-meta
{
  "id": "cute.tma.sm100_tma_2sm_load_multicast",
  "learned": false,
  "title": "SM100_TMA_2SM_LOAD_MULTICAST · 多播双 CTA TMA 加载",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMA_2SM_LOAD_MULTICAST": "多播双 CTA TMA 加载"
  },
  "knowledge_points": [
    "由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.",
    "各编译入口传入从 1 到 5 个坐标，核对同一操作类型按参数个数选出相应维度.",
    "额外传入 16 位 CTA 多播掩码，核对 PTX 的 multicast::cluster 限定名."
  ],
  "prerequisites": [
    "cute.tma.make_tma_atom"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/arch/copy_sm100_tma.hpp>

__global__ void compile_1d(void const* descriptor, uint64_t hint, uint16_t recipients, int32_t c0) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_MULTICAST::copy(descriptor, &completion, recipients, hint, destination, c0);
}

__global__ void compile_2d(void const* descriptor, uint64_t hint, uint16_t recipients, int32_t c0, int32_t c1) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_MULTICAST::copy(descriptor, &completion, recipients, hint, destination, c0, c1);
}

__global__ void compile_3d(void const* descriptor, uint64_t hint, uint16_t recipients, int32_t c0, int32_t c1, int32_t c2) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_MULTICAST::copy(descriptor, &completion, recipients, hint, destination, c0, c1, c2);
}

__global__ void compile_4d(void const* descriptor, uint64_t hint, uint16_t recipients, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_MULTICAST::copy(descriptor, &completion, recipients, hint, destination, c0, c1, c2, c3);
}

__global__ void compile_5d(void const* descriptor, uint64_t hint, uint16_t recipients, int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_MULTICAST::copy(descriptor, &completion, recipients, hint, destination, c0, c1, c2, c3, c4);
}
