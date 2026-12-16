/* demo-meta
{
  "id": "cute.arch.make_tma_copy",
  "learned": false,
  "title": "make_tma_copy / get_tma_tensor / ClusterTransactionBarrier / tma_store_arrive / tma_store_wait · 按事务字节等待复制",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "primitives": {
    "make_tma_copy": "绑定全局张量和共享布局以构造 TMA 搬运对象",
    "get_tma_tensor": "返回用来指定搬运位置的坐标张量",
    "ClusterTransactionBarrier": "按到达数和事务字节数跟踪完成状态",
    "tma_store_arrive": "提交本线程发起的 TMA 写出组",
    "tma_store_wait": "等待指定数量以外的写出组完成共享内存读取"
  },
  "knowledge_points": [
    "用 int 表示列步长, 使 32×8 的布局保留两轴. SW128 下连续轴有 32 个 float, 即 128 字节.",
    "加载等待 1024 字节到达. 写出提交后等待读完共享内存, 主机同步后逐项核对结果."
  ],
  "prerequisites": [
    "cute.arch.tile_to_shape",
    "cute.atom.make_tiled_copy",
    "cute.tensor.make_gmem_ptr"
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
