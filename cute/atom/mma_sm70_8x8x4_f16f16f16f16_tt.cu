/* demo-meta
{
  "id": "cute.atom.mma_sm70_8x8x4_f16f16f16f16_tt",
  "learned": false,
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "SM70_8x8x4_F16F16F16F16_TT · 8×8×4 FP16 输入和累加",
  "primitives": {
    "SM70_8x8x4_F16F16F16F16_TT": "8×8×4 FP16 输入和累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 TT 排列."
  },
  "knowledge_points": [
    "A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 4.5 的成对寄存器表示.",
    "TT 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 8 和 1."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.atom.mma_traits"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/arch/mma_sm70.hpp>
#include <cute/atom/mma_traits_sm70.hpp>
#include "mma_register_probe.hpp"

using Operation = cute::SM70_8x8x4_F16F16F16F16_TT;

__global__ void probe() {
    handbook::assert_mma_registers<Operation>(0x38003800u, 0x40004000u, 0x38003800u, 0x44804480u);
}

int main() {
    using Traits = cute::MMA_Traits<Operation>;
    static_assert(Traits::ALayout{}(0, 1) == 8);
    static_assert(Traits::BLayout{}(0, 1) == 1);

    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
