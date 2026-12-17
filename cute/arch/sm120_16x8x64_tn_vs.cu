/* demo-meta
{
  "id": "cute.arch.sm120_16x8x64_tn_vs",
  "learned": false,
  "title": "SM120_16x8x64_TN_VS · 密集 块缩放 16×8×64 MMA",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM120_16x8x64_TN_VS": "由一个 warp 执行的 E2M1 输入、FP32 累加操作。密集 块缩放 16×8×64 MMA."
  },
  "knowledge_points": [
    "编译 16×8×64 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.",
    "把 A 和 B 的独立缩放因子装入源寄存器.用 UE8M0 和 UE4M3 分别编译 VS=32、VS=16，核对 2X、4X 指令与缩放值宽度."
  ],
  "prerequisites": [
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.atom.c_registers",
    "cute.atom.d_registers",
    "cute.arch.gmma_fma",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.float_ue8m0_t",
    "cutlass.numeric.float_ue4m3_t"
  ],
  "cuda_arch": "sm_120a",
  "compile_only": true
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm120.hpp>

using Op32 = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue8m0_t, 32>;
static_assert(std::extent_v<Op32::DRegisters> == 4);

__global__ void compile_mma32(uint32_t const* left, uint32_t const* right, float const* accumulator,
                            float* output, uint32_t scale_a, uint32_t scale_b) {
    const auto* a = left + 4 * threadIdx.x;
    const auto* b = right + 2 * threadIdx.x;
    const auto* c = accumulator + 4 * threadIdx.x;
    Op32::DRegisters values;
    Op32::fma(values[0], values[1], values[2], values[3], a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3], uint16_t(scale_a), uint16_t(scale_b));
    for (int i = 0; i < 4; ++i) output[4 * threadIdx.x + i] = values[i];
}

using Op16 = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 16>;
static_assert(std::extent_v<Op16::DRegisters> == 4);

__global__ void compile_mma16(uint32_t const* left, uint32_t const* right, float const* accumulator,
                            float* output, uint32_t scale_a, uint32_t scale_b) {
    const auto* a = left + 4 * threadIdx.x;
    const auto* b = right + 2 * threadIdx.x;
    const auto* c = accumulator + 4 * threadIdx.x;
    Op16::DRegisters values;
    Op16::fma(values[0], values[1], values[2], values[3], a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3], uint32_t(scale_a), uint32_t(scale_b));
    for (int i = 0; i < 4; ++i) output[4 * threadIdx.x + i] = values[i];
}
