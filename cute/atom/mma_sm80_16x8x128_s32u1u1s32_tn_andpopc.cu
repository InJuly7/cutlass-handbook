/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x128_s32u1u1s32_tn_andpopc",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x128_S32U1U1S32_TN_ANDPOPC · warp 级按位与及计数 mma.sync指令家族",
  "primitives": {
    "SM80_16x8x128_S32U1U1S32_TN_ANDPOPC": "warp 级按位与及计数 mma.sync，通过类型选择 tile 形状及输入和累加格式。"
  },
  "knowledge_points": [
    "用重复位型 0011 与 0101 验证 按位与并计数，再加上初始累加值 3，结果为 35.",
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
    "SM80_16x8x256_S32U1U1S32_TN_ANDPOPC", "SM80_8x8x128_S32U1U1S32_TN_ANDPOPC"
  ]
}
*/
#include <cute/arch/mma_sm80.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM80_16x8x128_S32U1U1S32_TN_ANDPOPC;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x33333333u, 0x55555555u, 3u, 35u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
