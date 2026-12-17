/* demo-meta
{
  "id": "cute.arch.sm100_tmem_load_stat_32dp32b32x",
  "learned": false,
  "title": "SM100_TMEM_LOAD_STAT_32dp32b32x · 32 条数据通道、32 位模式、重复 32 次的 TMEM 加载并规约",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMEM_LOAD_STAT_32dp32b32x": "32 条数据通道、32 位模式、重复 32 次的 TMEM 加载并规约"
  },
  "knowledge_points": [
    "核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.",
    "额外返回一个 FP32 行最大值，通过 tcgen05.ld.red 的独立目的操作数写出."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers",
    "cute.arch.fence_view_async_tmem_load"
  ],
  "cuda_arch": "sm_103a",
  "compile_only": true
}
*/
#include <cute/arch/copy_sm100.hpp>
#include "tmem_copy_probe.hpp"

using Operation = cute::SM100::TMEM::LOAD_STAT::SM100_TMEM_LOAD_STAT_32dp32b32x;
static constexpr std::size_t Words = std::extent_v<Operation::DRegisters>;
static_assert(Words == 32);
static_assert(std::extent_v<Operation::SRegisters> == 1);

template<std::size_t... I>
__device__ void load_row(uint32_t address, uint32_t* values, float& maximum,
                         std::index_sequence<I...>) {
    Operation::DRegisters words{};
    float row_max;
    Operation::copy(address, words[I]..., row_max);
    cutlass::arch::fence_view_async_tmem_load();
    ((values[I] = words[I]), ...);
    maximum = row_max;
}

__global__ void compile_load(uint32_t address, uint32_t* values, float* maxima) {
    load_row(address, values + threadIdx.x * Words, maxima[threadIdx.x],
             std::make_index_sequence<Words>{});
}
