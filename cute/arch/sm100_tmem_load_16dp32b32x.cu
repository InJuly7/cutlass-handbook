/* demo-meta
{
  "id": "cute.arch.sm100_tmem_load_16dp32b32x",
  "learned": false,
  "title": "SM100_TMEM_LOAD_16dp32b32x · 16 条数据通道、32 位模式、重复 32 次的 TMEM 加载",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMEM_LOAD_16dp32b32x": "16 条数据通道、32 位模式、重复 32 次的 TMEM 加载"
  },
  "knowledge_points": [
    "核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.",
    "PTX 的 16x32bx2 从两个位置取数，第二个位置使用固定立即数 32."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers",
    "cute.arch.fence_view_async_tmem_load"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/arch/copy_sm100.hpp>
#include "tmem_copy_probe.hpp"

using Operation = cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_16dp32b32x;
static constexpr std::size_t Words = std::extent_v<Operation::DRegisters>;
static_assert(Words == 32);
static_assert(std::extent_v<Operation::SRegisters> == 1);

__global__ void compile_load(uint32_t address, uint32_t* values) {
    handbook::emit_tmem_load<Operation>(address, values + threadIdx.x * Words, std::make_index_sequence<Words>{});
}
