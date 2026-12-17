/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x64_s32u4u4s32_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x64_S32U4U4S32_TN · 16×8×64 U4×U4 整数累加",
  "primitives": {
    "SM80_16x8x64_S32U4U4S32_TN": "16×8×64 U4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "按输入符号解释 A=14、B=13，验证每个累加结果的 32 位表示等于 3+64×(14)×(13)."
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

using Operation = cute::SM80_16x8x64_S32U4U4S32_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0xeeeeeeeeu, 0xddddddddu, 3u, 0x00002d83u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
