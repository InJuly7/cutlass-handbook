/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x4_f32tf32tf32f32_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x16_F16F16F16F16_TN · warp 级 mma.sync设备验证",
  "primitives": {
    "SM80_16x8x16_F16F16F16F16_TN": "warp 级 mma.sync，通过类型选择 tile 形状及输入和累加格式。"
  },
  "knowledge_points": [
    "A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.atom.mma_sm75_8x8x16_s32s8s8s32_tn"
  ],
  "cuda_arch": "sm_90a",
  "continuation_of": "cute.atom.mma_sm75_8x8x16_s32s8s8s32_tn"
}
*/
#include <cute/arch/mma_sm80.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM80_16x8x4_F32TF32TF32F32_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x3f000000u, 0x40000000u, 3.25f, 7.25f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
