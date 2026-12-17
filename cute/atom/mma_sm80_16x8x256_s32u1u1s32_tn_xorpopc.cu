/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x256_s32u1u1s32_tn_xorpopc",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x256_S32U1U1S32_TN_XORPOPC · 16×8×256 异或并计数",
  "primitives": {
    "SM80_16x8x256_S32U1U1S32_TN_XORPOPC": "16×8×256 异或并计数的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "用重复位型 0011 与 0101 验证 异或并计数，再加上初始累加值 3，结果为 131.",
    "用 sm_80 生成 PTX 并核对 xor.popc 指令. 固定 CUTLASS 的该包装只在较早架构启用."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers"
  ],
  "cuda_arch": "sm_80",
  "compile_only": true
}
*/
#include <cute/arch/mma_sm80.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM80_16x8x256_S32U1U1S32_TN_XORPOPC;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x33333333u, 0x55555555u, 3u, 131u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
