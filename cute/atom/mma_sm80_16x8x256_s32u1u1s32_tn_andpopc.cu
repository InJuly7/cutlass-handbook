/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x256_s32u1u1s32_tn_andpopc",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x256_S32U1U1S32_TN_ANDPOPC · 16×8×256 按位与并计数",
  "primitives": {
    "SM80_16x8x256_S32U1U1S32_TN_ANDPOPC": "16×8×256 按位与并计数的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "用重复位型 0011 与 0101 验证 按位与并计数，再加上初始累加值 3，结果为 67."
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

using Operation = cute::SM80_16x8x256_S32U1U1S32_TN_ANDPOPC;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x33333333u, 0x55555555u, 3u, 67u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
