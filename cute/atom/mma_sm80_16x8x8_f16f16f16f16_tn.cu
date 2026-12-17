/* demo-meta
{
  "id": "cute.atom.mma_sm80_16x8x8_f16f16f16f16_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_16x8x8_F16F16F16F16_TN · 16×8×8 FP16 输入和累加",
  "primitives": {
    "SM80_16x8x8_F16F16F16F16_TN": "16×8×8 FP16 输入和累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 8.5 的成对寄存器表示."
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

using Operation = cute::SM80_16x8x8_F16F16F16F16_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x38003800u, 0x40004000u, 0x38003800u, 0x48404840u);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
