/* demo-meta
{
  "id": "cute.atom.mma_sm89_16x8x32_f32e4m3e4m3f32_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM89_16x8x32_F32E4M3E4M3F32_TN · 16×8×32 E4M3×E4M3 与 FP32 累加",
  "primitives": {
    "SM89_16x8x32_F32E4M3E4M3F32_TN": "16×8×32 E4M3×E4M3 与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加."
  },
  "knowledge_points": [
    "按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75."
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
