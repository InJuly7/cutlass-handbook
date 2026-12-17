/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x16_s32s8s8s32_tn_saturate",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x16_S32S8S8S32_TN_SATURATE · 16×8×16 带饱和的整数累加",
  "primitives": {
    "SM80_16x8x16_S32S8S8S32_TN_SATURATE": "16×8×16 带饱和的整数累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "以接近 INT32_MAX 的 C 累加正贡献，验证 D 饱和到最大有符号整数."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/arch/mma_sm80.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM80_16x8x16_S32S8S8S32_TN_SATURATE;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0xfefefefeu, 0xfdfdfdfdu, 0x7ffffffeu, 0x7fffffffu);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
