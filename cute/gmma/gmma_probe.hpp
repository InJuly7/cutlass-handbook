#pragma once

#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>

namespace handbook {

template<class Op, bool KMajorA, bool KMajorB>
__device__ void assert_gmma() {
    using namespace cute;
    using Traits = MMA_Traits<Op>;
    using A = typename Traits::ValTypeA;
    using B = typename Traits::ValTypeB;
    constexpr auto dims = typename Traits::Shape_MNK{};
    constexpr int n = size<1>(dims);
    constexpr int k = size<2>(dims);
    constexpr bool register_a = sizeof(typename Op::ARegisters) == 4 * sizeof(uint32_t);

    auto mma = make_tiled_mma(MMA_Atom<Op>{});
    auto lane = mma.get_slice(threadIdx.x);
    using LayoutB = std::conditional_t<KMajorB, GMMA::Layout_K_SW32_Atom<B>, GMMA::Layout_MN_INTER_Atom<B>>;
    constexpr auto layout_b = tile_to_shape(LayoutB{}, make_shape(Int<n>{}, Int<k>{}));
    alignas(1024) __shared__ B right[cosize(layout_b)];
    auto b = make_tensor(make_smem_ptr(right), layout_b);
    for (int i = threadIdx.x; i < n * k; i += 128) {
        int col = i % n, depth = i / n;
        b(col, depth) = B(float(1 + col % 2 + depth % 2));
    }

    auto c = make_tensor<float>(make_shape(_64{}, Int<n>{}));
    auto acc = lane.partition_fragment_C(c);
    clear(acc);
    warpgroup_fence_operand(acc);

    if constexpr (register_a) {
        auto x = lane.partition_fragment_A(make_tensor<A>(make_shape(_64{}, Int<k>{})));
        auto coords = lane.partition_A(make_identity_tensor(make_shape(_64{}, Int<k>{})));
        for (int i = 0; i < size(x); ++i) {
            auto coord = coords(i);
            x(i) = A(float(1 + get<0>(coord) % 2 + get<1>(coord) % 2));
        }
        warpgroup_fence_operand(x);
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
        auto y = lane.make_fragment_B(lane.partition_B(b));
        warpgroup_arrive();
        gemm(mma, x, y, acc);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(x);
    } else {
        using LayoutA = std::conditional_t<KMajorA, GMMA::Layout_K_SW32_Atom<A>, GMMA::Layout_MN_INTER_Atom<A>>;
        constexpr auto layout_a = tile_to_shape(LayoutA{}, make_shape(_64{}, Int<k>{}));
        alignas(1024) __shared__ A left[cosize(layout_a)];
        auto a = make_tensor(make_smem_ptr(left), layout_a);
        for (int i = threadIdx.x; i < 64 * k; i += 128) {
            int row = i % 64, depth = i / 64;
            a(row, depth) = A(float(1 + row % 2 + depth % 2));
        }
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
        auto x = lane.make_fragment_A(lane.partition_A(a));
        auto y = lane.make_fragment_B(lane.partition_B(b));
        warpgroup_arrive();
        gemm(mma, x, y, acc);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
    }
    warpgroup_fence_operand(acc);

    static_assert(size(acc) == n / 2);
    auto output_coords = lane.partition_C(make_identity_tensor(make_shape(_64{}, Int<n>{})));
    for (int i = 0; i < size(acc); ++i) {
        auto coord = output_coords(i);
        int a = 1 + get<0>(coord) % 2;
        int b = 1 + get<1>(coord) % 2;
        float expected = float((a * b + (a + 1) * (b + 1)) * (k / 2));
        assert(acc(i) == expected);
    }
}

}
