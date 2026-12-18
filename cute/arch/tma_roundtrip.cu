/* demo-meta
{
  "id": "cute.arch.tma_roundtrip",
  "learned": false,
  "title": "组合 · 一个 warp 协同完成 TMA 往返复制",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "32 个线程共享一个屏障, 只有线程 0 提交操作, 全部线程等待 1024 字节到达.",
    "主机同步后验证全部 256 个元素."
  ],
  "prerequisites": [
    "cute.arch.get_tma_tensor",
    "cute.tensor.make_smem_ptr",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.arch.transaction_barrier",
    "cute.arch.fence_view_async_shared",
    "cute.arch.tma_store_wait",
    "cute.arch.with",
    "cute.arch.arrive_and_expect_tx"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;
using BlockShape = decltype(make_shape(_32{}, _8{}));
using LayoutS = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, BlockShape{}));

template<class Load, class Store>
__global__ void roundtrip(CUTE_GRID_CONSTANT Load const load,
                          CUTE_GRID_CONSTANT Store const store) {
    alignas(1024) __shared__ float storage[cosize(LayoutS{})];
    __shared__ uint64_t barrier;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    auto s = make_tensor(make_smem_ptr(storage), LayoutS{});
    auto x = load.get_tma_tensor(BlockShape{});
    auto y = store.get_tma_tensor(BlockShape{});
    auto reader = load.get_slice(0);
    auto writer = store.get_slice(0);
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, size(s) * sizeof(float));
        copy(load.with(barrier), reader.partition_S(x), reader.partition_D(s));
    }
    __syncthreads();
    Barrier::wait(&barrier, 0);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    if (threadIdx.x == 0) {
        copy(store, writer.partition_S(s), writer.partition_D(y));
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    float *src, *dst;
    constexpr int count = size(BlockShape{});
    check(cudaMallocManaged(&src, count * sizeof(float)));
    check(cudaMallocManaged(&dst, count * sizeof(float)));
    for (int i = 0; i < count; ++i) {
        src[i] = i + 1;
        dst[i] = 0;
    }
    int leading_dim = size<0>(BlockShape{});
    auto global = make_layout(BlockShape{}, make_stride(_1{}, leading_dim));
    auto x = make_tensor(make_gmem_ptr(src), global);
    auto y = make_tensor(make_gmem_ptr(dst), global);
    auto load = make_tma_copy(SM90_TMA_LOAD{}, x, LayoutS{}, BlockShape{}, _1{});
    auto store = make_tma_copy(SM90_TMA_STORE{}, y, LayoutS{}, BlockShape{}, _1{});
    roundtrip<<<1, 32>>>(load, store);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(dst[i] == src[i]);
    check(cudaFree(src));
    check(cudaFree(dst));
}
