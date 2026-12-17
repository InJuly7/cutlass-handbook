/* demo-meta
{
  "id": "cute.arch.sm100_mma_mxf4_ss",
  "learned": false,
  "title": "SM100_MMA_MXF4_SS · 1 CTA 块缩放 FP4 UMMA",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_MMA_MXF4_SS": "1 CTA 块缩放 FP4 UMMA，A 使用共享内存描述符，输出写入 Tensor Memory."
  },
  "knowledge_points": [
    "A 通过共享内存描述符传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.",
    "分别编译 16 和 32 元素缩放块，两路缩放操作数都传 TMEM 地址，并区分 FP4 指令的块缩放限定名."
  ],
  "prerequisites": [
    "cute.arch.sm100_mma_f16bf16_ss",
    "cute.arch.gmma_fma",
    "cute.atom.a_registers",
    "cute.atom.c_registers",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.float_ue4m3_t",
    "cutlass.numeric.float_ue8m0_t"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm100_umma.hpp>

using Input = cutlass::float_e2m1_t;
constexpr auto Major = cute::UMMA::Major::K;

using Vector16 = cute::SM100_MMA_MXF4_SS<Input, Input, float, cutlass::float_ue4m3_t, 128, 64, 16, Major, Major>;
using Vector32 = cute::SM100_MMA_MXF4_SS<Input, Input, float, cutlass::float_ue8m0_t, 128, 64, 32, Major, Major>;

__global__ void compile_block16(uint64_t a, uint64_t b, uint32_t dst, uint32_t keep, uint64_t descriptor,
                                uint32_t scale_a, uint32_t scale_b) {
    Vector16::fma(a, b, dst, keep, descriptor, scale_a, scale_b);
}

__global__ void compile_block32(uint64_t a, uint64_t b, uint32_t dst, uint32_t keep, uint64_t descriptor,
                                uint32_t scale_a, uint32_t scale_b) {
    Vector32::fma(a, b, dst, keep, descriptor, scale_a, scale_b);
}
