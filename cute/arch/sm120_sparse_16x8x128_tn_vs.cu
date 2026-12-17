/* demo-meta
{
  "id": "cute.arch.sm120_sparse_16x8x128_tn_vs",
  "learned": false,
  "title": "SM120_SPARSE_16x8x128_TN_VS · 结构化稀疏 块缩放 16×8×128 MMA",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM120_SPARSE_16x8x128_TN_VS": "由一个 warp 执行的 E2M1 输入、FP32 累加操作。结构化稀疏 块缩放 16×8×128 MMA."
  },
  "knowledge_points": [
    "编译 16×8×128 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.",
    "E 寄存器传入结构化稀疏元数据，生成 ordered_metadata 指令.",
    "把 A 和 B 的独立缩放因子装入源寄存器.用 UE8M0 和 UE4M3 分别编译 VS=64、VS=32，核对 2X、4X 指令与缩放值宽度."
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
#include <cute/arch/mma_sm120_sparse.hpp>

using Op64 = cute::SM120::BLOCKSCALED::SPARSE::SM120_SPARSE_16x8x128_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue8m0_t, 64>;
static_assert(std::extent_v<Op64::DRegisters> == 4);

__global__ void compile_mma64(uint32_t const* left, uint32_t const* right, float const* accumulator,
                            float* output, uint32_t metadata, uint32_t scale_a, uint32_t scale_b) {
    const auto* a = left + 4 * threadIdx.x;
    const auto* b = right + 4 * threadIdx.x;
    const auto* c = accumulator + 4 * threadIdx.x;
    Op64::DRegisters values;
    Op64::fma(values[0], values[1], values[2], values[3], a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], metadata, uint16_t(scale_a), uint16_t(scale_b));
    for (int i = 0; i < 4; ++i) output[4 * threadIdx.x + i] = values[i];
}

using Op32 = cute::SM120::BLOCKSCALED::SPARSE::SM120_SPARSE_16x8x128_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 32>;
static_assert(std::extent_v<Op32::DRegisters> == 4);

__global__ void compile_mma32(uint32_t const* left, uint32_t const* right, float const* accumulator,
                            float* output, uint32_t metadata, uint32_t scale_a, uint32_t scale_b) {
    const auto* a = left + 4 * threadIdx.x;
    const auto* b = right + 4 * threadIdx.x;
    const auto* c = accumulator + 4 * threadIdx.x;
    Op32::DRegisters values;
    Op32::fma(values[0], values[1], values[2], values[3], a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], metadata, uint32_t(scale_a), uint32_t(scale_b));
    for (int i = 0; i < 4; ++i) output[4 * threadIdx.x + i] = values[i];
}
