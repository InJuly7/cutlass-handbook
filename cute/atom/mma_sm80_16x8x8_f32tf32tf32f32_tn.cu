/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x8_f32tf32tf32f32_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x8_F32TF32TF32F32_TN · 16×8×8 TF32TF32 输入与 FP32 累加",
  "primitives": {
    "SM80_16x8x8_F32TF32TF32F32_TN": "16×8×8 TF32TF32 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 8 项相加的精确结果."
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

using Operation = cute::SM80_16x8x8_F32TF32TF32F32_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x3f000000u, 0x40000000u, 3.25f, 11.25f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
