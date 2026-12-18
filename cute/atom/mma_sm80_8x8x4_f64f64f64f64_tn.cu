/* demo-meta
{
  "id": "cute.atom.mma_sm80_8x8x4_f64f64f64f64_tn",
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
    "用带小数的 FP64 初始值核对输出低位精度."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.atom.mma_sm80_16x8x4_f32tf32tf32f32_tn"
  ],
  "cuda_arch": "sm_90a",
  "continuation_of": "cute.atom.mma_sm80_16x8x4_f32tf32tf32f32_tn"
}
*/
#include <cute/arch/mma_sm80.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM80_8x8x4_F64F64F64F64_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0.5, 2.0, 1048576.0000000002, 1048580.0000000002);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
