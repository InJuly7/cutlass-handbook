/* demo-meta
{
  "id": "cute.arch.sm100_utccp_4x32dp128bit_1cta",
  "learned": false,
  "title": "SM100_UTCCP_4x32dp128bit_1cta · 1 CTA 共享内存到 TMEM 搬运",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_UTCCP_4x32dp128bit_1cta": "1 CTA 共享内存到 TMEM 搬运"
  },
  "knowledge_points": [
    "把 64 位共享内存描述符和 32 位 TMEM 地址传给 1 CTA 版本的 copy，以 warpx4 分发 32×128 位模式."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/copy_sm100.hpp>

using Operation = cute::SM100::TMEM::UTCCP::SM100_UTCCP_4x32dp128bit_1cta;
static_assert(std::is_same_v<Operation::SRegisters,uint64_t[1]>);
static_assert(std::is_same_v<Operation::DRegisters,uint32_t[1]>);

__global__ void compile_copy(uint64_t shared_descriptor, uint32_t tmem_address) {
    if (threadIdx.x == 0) Operation::copy(shared_descriptor, tmem_address);
}
