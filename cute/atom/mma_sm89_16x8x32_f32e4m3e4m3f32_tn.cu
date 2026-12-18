/* demo-meta
{
  "id": "cute.atom.mma_sm89_16x8x32_f32e4m3e4m3f32_tn",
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
    "按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.atom.mma_sm80_8x8x4_f64f64f64f64_tn"
  ],
  "cuda_arch": "sm_90a",
  "continuation_of": "cute.atom.mma_sm80_8x8x4_f64f64f64f64_tn"
}
*/
#include <cute/arch/mma_sm89.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM89_16x8x32_F32E4M3E4M3F32_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x30303030u, 0x3c3c3c3cu, 3.25f, 27.25f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
