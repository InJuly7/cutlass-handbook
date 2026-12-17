/* demo-meta
{
  "id": "cute.tma.sm100_tma_2sm_load_3d",
  "learned": false,
  "title": "SM100_TMA_2SM_LOAD_3D · 普通双 CTA TMA 加载",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMA_2SM_LOAD_3D": "普通双 CTA TMA 加载"
  },
  "knowledge_points": [
    "由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.",
    "设备入口接收 3 个 32 位张量坐标，核对生成 3D 的 cta_group::2 指令."
  ],
  "prerequisites": [
    "cute.tma.make_tma_atom"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/arch/copy_sm100_tma.hpp>

__global__ void compile_3d(void const* descriptor, uint64_t hint, int32_t c0, int32_t c1, int32_t c2) {
    alignas(128) __shared__ unsigned char destination[128];
    __shared__ uint64_t completion;
    if (threadIdx.x == 0)
        cute::SM100_TMA_2SM_LOAD_3D::copy(descriptor, &completion, hint, destination, c0, c1, c2);
}
