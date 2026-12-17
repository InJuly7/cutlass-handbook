/* demo-meta
{
  "id": "cute.atom.mma_sm80_8x8x4_f64f64f64f64_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM80_8x8x4_F64F64F64F64_TN · 8×8×4 FP64 输入和累加",
  "primitives": {
    "SM80_8x8x4_F64F64F64F64_TN": "8×8×4 FP64 输入和累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "用带小数的 FP64 初始值核对输出低位精度."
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

using Operation = cute::SM80_8x8x4_F64F64F64F64_TN;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0.5, 2.0, 1048576.0000000002, 1048580.0000000002);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
