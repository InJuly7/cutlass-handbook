/* demo-meta
{
  "id": "cute.arch.sm100_tmem_store_16dp128b16x",
  "learned": false,
  "title": "SM100_TMEM_STORE_16dp128b16x · 16 条数据通道、128 位模式、重复 16 次的 TMEM 存储",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMEM_STORE_16dp128b16x": "16 条数据通道、128 位模式、重复 16 次的 TMEM 存储"
  },
  "knowledge_points": [
    "核对每 lane 的 32 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers",
    "cute.arch.fence_view_async_tmem_store"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/arch/copy_sm100.hpp>
#include "tmem_copy_probe.hpp"

using Operation = cute::SM100::TMEM::STORE::SM100_TMEM_STORE_16dp128b16x;
static constexpr std::size_t Words = std::extent_v<Operation::SRegisters>;
static_assert(Words == 32);
static_assert(std::extent_v<Operation::DRegisters> == 1);

__global__ void compile_store(uint32_t address, uint32_t const* values) {
    handbook::emit_tmem_store<Operation>(address, values + threadIdx.x * Words, std::make_index_sequence<Words>{});
}
