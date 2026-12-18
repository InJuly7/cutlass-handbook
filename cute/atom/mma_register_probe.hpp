#pragma once

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace handbook {

template<class Op, class D, class A, class B, class C,
         std::size_t... Di, std::size_t... Ai, std::size_t... Bi, std::size_t... Ci>
__device__ void mma_from_registers(D& d, A const& a, B const& b, C const& c,
                                  std::index_sequence<Di...>, std::index_sequence<Ai...>,
                                  std::index_sequence<Bi...>, std::index_sequence<Ci...>) {
    Op::fma(d[Di]..., a[Ai]..., b[Bi]..., c[Ci]...);
}

template<class Op>
__device__ void assert_mma_registers(
    std::remove_extent_t<typename Op::ARegisters> a_word,
    std::remove_extent_t<typename Op::BRegisters> b_word,
    std::remove_extent_t<typename Op::CRegisters> initial,
    std::remove_extent_t<typename Op::DRegisters> expected) {
    typename Op::ARegisters a{};
    typename Op::BRegisters b{};
    typename Op::CRegisters c{};
    typename Op::DRegisters d{};

    for (auto& word : a) word = a_word;
    for (auto& word : b) word = b_word;
    for (auto& word : c) word = initial;

    mma_from_registers<Op>(d, a, b, c,
        std::make_index_sequence<std::extent_v<decltype(d)>>{},
        std::make_index_sequence<std::extent_v<decltype(a)>>{},
        std::make_index_sequence<std::extent_v<decltype(b)>>{},
        std::make_index_sequence<std::extent_v<decltype(c)>>{});
    for (auto value : d) assert(value == expected);
}

}
