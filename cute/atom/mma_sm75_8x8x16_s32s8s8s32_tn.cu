/* demo-meta
{
  "id": "cute.atom.mma_sm75_8x8x16_s32s8s8s32_tn",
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
    "按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+16×(-2)×(-3)."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.atom.sm80_mma_bf16_f32"
  ],
  "cuda_arch": "sm_90a",
  "continuation_of": "cute.atom.sm80_mma_bf16_f32"
}
*/
#include <cute/arch/mma_sm75.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM75_8x8x16_S32S8S8S32_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0xfefefefeu, 0xfdfdfdfdu, 3u, 0x00000063u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
