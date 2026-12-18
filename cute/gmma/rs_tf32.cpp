/* demo-meta
{
  "id": "cute.gmma.rs_tf32",
  "learned": false,
  "title": "MMA_64x8x8_F32TF32TF32_RS_TN · WGMMA 寄存器 A、共享内存 B指令家族",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_64x8x8_F32TF32TF32_RS_TN": "WGMMA 寄存器 A、共享内存 B，通过类型选择 tile 形状及输入和累加格式。"
  },
  "knowledge_points": [
    "每线程 A 操作数由 4 个 uint32_t 表示. B 用一个 64 位描述符, C 有 4 个 float.",
    "指令类型的形状或数据格式变化属于同一指令家族。后续设备实验验证代表性用法。"
  ],
  "prerequisites": [
    "cute.arch.gmma_n8",
    "cute.arch.gmma_fma",
    "cute.atom.a_registers",
    "cute.atom.b_registers",
    "cute.gmma.major",
    "cute.atom.c_registers",
    "cutlass.pipeline.warpgroup_size"
  ],
  "variants": [
    "MMA_64x8x32_F32E4M3E4M3_RS_TN",
    "MMA_64x16x16_F32F16F16_RS",
    "MMA_64x16x8_F32TF32TF32_RS_TN",
    "MMA_64x16x32_F32E4M3E4M3_RS_TN",
    "MMA_64x24x32_F32E4M3E4M3_RS_TN",
    "MMA_64x32x32_F32E4M3E4M3_RS_TN",
    "MMA_64x64x32_F32E4M3E4M3_RS_TN",
    "MMA_64x128x32_F32E4M3E4M3_RS_TN",
    "MMA_64x32x16_F32F16F16_RS",
    "MMA_64x64x16_F32F16F16_RS",
    "MMA_64x128x16_F32F16F16_RS",
    "MMA_64x256x16_F32F16F16_RS",
    "MMA_64x32x8_F32TF32TF32_RS_TN",
    "MMA_64x64x8_F32TF32TF32_RS_TN",
    "MMA_64x128x8_F32TF32TF32_RS_TN",
    "MMA_64x256x8_F32TF32TF32_RS_TN",
    "MMA_64x64x16_F32BF16BF16_RS",
    "MMA_64x256x16_F32BF16BF16_RS"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm90_gmma.hpp>

int main() {
    using Op = cute::SM90::GMMA::MMA_64x8x8_F32TF32TF32_RS_TN<>;
    static_assert(std::is_same_v<Op::ARegisters, uint32_t[4]>);
    static_assert(std::is_same_v<Op::BRegisters, uint64_t[1]>);
    static_assert(std::is_same_v<Op::CRegisters, float[4]>);
}
