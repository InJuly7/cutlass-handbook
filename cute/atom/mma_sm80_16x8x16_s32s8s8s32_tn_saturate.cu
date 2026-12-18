/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x16_s32s8s8s32_tn_saturate",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x16_S32S8S8S32_TN_SATURATE · warp 级饱和累加 mma.sync指令家族",
  "primitives": {
    "SM80_16x8x16_S32S8S8S32_TN_SATURATE": "warp 级饱和累加 mma.sync，通过类型选择 tile 形状及输入和累加格式。"
  },
  "knowledge_points": [
    "以接近 INT32_MAX 的 C 累加正贡献，验证 D 饱和到最大有符号整数.",
    "相同运算及累加语义的其他 tile 形状归入这一家族。"
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers"
  ],
  "cuda_arch": "sm_90a",
  "variants": [
    "SM80_16x8x32_S32S8S8S32_TN_SATURATE", "SM80_8x8x16_S32S8S8S32_TN_SATURATE"
  ]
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
