/* demo-meta
{
  "id": "cutlass.pipeline.tma",
  "learned": false,
  "title": "SM90 用 TMA 往返复制一块矩阵",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "tags": [
    "lei",
    "tma"
  ],
  "knowledge_points": [
    "用 int 表示列步长, 避免 CuTe 把 32x8 合并成一维. SW128 下连续轴是 32 个 float (128 字节)",
    "make_tma_copy 绑定 make_gmem_ptr 标记的全局地址与 tile_to_shape 生成的共享布局. get_tma_tensor 提供坐标, get_slice(0) 负责单播分片",
    "ClusterTransactionBarrier 按字节等待 load. store 用 tma_store_arrive 提交并用 tma_store_wait<0> 等待读完共享内存"
  ],
  "prerequisites": [
    "cutlass.pipeline.bytes",
    "cute.algorithm.tiled_copy"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L182-L191",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L209-L212",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L221-L226",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L92-L96",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L108-L113",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L128-L137",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L148-L152",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L160-L164"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;
using BlockShape = Shape<_32, _8>;
using LayoutS = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, BlockShape{}));

template<class Load, class Store>
__global__ void roundtrip(CUTE_GRID_CONSTANT Load const load,
                          CUTE_GRID_CONSTANT Store const store) {
    alignas(1024) __shared__ float storage[cosize_v<LayoutS>];
    __shared__ uint64_t barrier;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    auto s = make_tensor(make_smem_ptr(storage), LayoutS{});
    auto x = load.get_tma_tensor(BlockShape{});
    auto y = store.get_tma_tensor(BlockShape{});
    auto reader = load.get_slice(0);
    auto writer = store.get_slice(0);
    Barrier::init(&barrier, 1);
    cutlass::arch::fence_barrier_init();
    Barrier::arrive_and_expect_tx(&barrier, size(s) * sizeof(float));
    copy(load.with(barrier), reader.partition_S(x), reader.partition_D(s));
    Barrier::wait(&barrier, 0);
    cutlass::arch::fence_view_async_shared();
    copy(store, writer.partition_S(s), writer.partition_D(y));
    tma_store_arrive();
    tma_store_wait<0>();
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
    roundtrip<<<1, 1>>>(load, store);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(dst[i] == src[i]);
    check(cudaFree(src));
    check(cudaFree(dst));
}
