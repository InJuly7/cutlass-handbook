/* demo-meta
{
  "id": "cute.gmma.ss_bf16",
  "learned": false,
  "title": "MMA_64x64x16_F32BF16BF16_SS · BF16 从两个共享内存描述符读取",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_64x64x16_F32BF16BF16_SS": "指定 WGMMA 指令的输入格式、操作数来源和累加形状."
  },
  "knowledge_points": [
    "每线程 A 操作数由 1 个 uint64_t 表示. B 用一个 64 位描述符, C 有 32 个 float."
  ],
  "prerequisites": [
    "cute.gmma.ss_64",
    "cute.arch.gmma_fma",
    "cute.atom.a_registers",
    "cute.atom.b_registers"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm90_gmma.hpp>

int main() {
    using Op = cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
    static_assert(std::is_same_v<Op::ARegisters, uint64_t[1]>);
    static_assert(std::is_same_v<Op::BRegisters, uint64_t[1]>);
    static_assert(std::is_same_v<Op::CRegisters, float[32]>);
}
