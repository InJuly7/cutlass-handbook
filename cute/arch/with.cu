/* demo-meta
{
  "id": "cute.arch.with",
  "learned": false,
  "title": "with - 绑定加载完成屏障",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "with": "把加载描述符和完成屏障绑定成可执行的加载对象."
  },
  "knowledge_points": [
    "在真实共享内存屏障上绑定 TMA 加载计划, 线程 0 提交一次 1024 字节加载; 整个 warp 等待相位结束并核对数据."
  ],
  "prerequisites": [
    "cute.arch.make_tma_copy",
    "cute.arch.transaction_barrier",
    "cute.arch.get_tma_tensor",
    "cute.arch.arrive_and_expect_tx",
    "cute.tensor.make_smem_ptr",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;
using BlockShape = decltype(make_shape(_32{}, _8{}));
using SmemLayout = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, BlockShape{}));

template<class Load>
__global__ void probe(CUTE_GRID_CONSTANT Load const load) {
    alignas(1024) __shared__ float memory[cosize(SmemLayout{})];
    __shared__ uint64_t barrier;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    auto smem = make_tensor(make_smem_ptr(memory), SmemLayout{});
    auto coords = load.get_tma_tensor(BlockShape{});
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, 256 * sizeof(float));
        auto bound = load.with(barrier);
        static_assert(!std::is_same_v<decltype(bound), Load>);
        auto thread = load.get_slice(0);
        copy(bound, thread.partition_S(coords), thread.partition_D(smem));
    }
    __syncwarp();
    Barrier::wait(&barrier, 0);
    for (int i = threadIdx.x; i < 256; i += 32)
        assert(smem(i) == float(i + 1));
}

int main() {
    float* data = nullptr;
    assert(cudaMallocManaged(&data, 256 * sizeof(float)) == cudaSuccess);
    for (int i = 0; i < 256; ++i) data[i] = float(i + 1);
    auto layout = make_layout(BlockShape{}, make_stride(_1{}, int(32)));
    auto global = make_tensor(make_gmem_ptr(data), layout);
    auto load = make_tma_copy(SM90_TMA_LOAD{}, global, SmemLayout{}, BlockShape{}, _1{});
    probe<<<1, 32>>>(load);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaFree(data) == cudaSuccess);
}
