#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <cutlass/arch/barrier.h>

namespace handbook {

template<class Op, std::size_t... I>
__device__ void emit_tmem_load(uint32_t address, uint32_t* result, std::index_sequence<I...>) {
    typename Op::DRegisters words{};
    Op::copy(address, words[I]...);
    cutlass::arch::fence_view_async_tmem_load();
    ((result[I] = words[I]), ...);
}

template<class Op, std::size_t... I>
__device__ void emit_tmem_store(uint32_t address, uint32_t const* source, std::index_sequence<I...>) {
    Op::copy(source[I]..., address);
    cutlass::arch::fence_view_async_tmem_store();
}

}
