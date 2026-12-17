/* demo-meta
{
  "id": "cute.arch.sm100_mma_f8f6f4_2x1sm_ts",
  "learned": false,
  "title": "SM100_MMA_F8F6F4_2x1SM_TS · 2 CTA FP8 UMMA",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_MMA_F8F6F4_2x1SM_TS": "2 CTA FP8 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory."
  },
  "knowledge_points": [
    "A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址."
  ],
  "prerequisites": [
    "cute.arch.sm100_mma_f16bf16_ss",
    "cute.arch.gmma_fma",
    "cute.atom.a_registers",
    "cute.atom.c_registers",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm100_umma.hpp>

using Input = cutlass::float_e4m3_t;
constexpr auto Major = cute::UMMA::Major::K;
using Operation = cute::SM100_MMA_F8F6F4_2x1SM_TS<Input, Input, float, 128, 64, Major, Major>;
static_assert(std::is_same_v<Operation::ARegisters, uint32_t[1]>);
static_assert(std::is_same_v<Operation::CRegisters, uint32_t[1]>);

__global__ void compile_mma(uint32_t a, uint64_t b, uint32_t dst, uint32_t keep, uint64_t descriptor) {
    Operation::fma(a, b, dst, keep, descriptor);
}
