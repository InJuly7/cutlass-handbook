/* demo-meta
{
  "id": "cute.cluster.tma_multicast_5d",
  "learned": false,
  "title": "SM90_TMA_LOAD_MULTICAST_5D · 向两个块多播 5 维张量的一块",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_LOAD_MULTICAST_5D": "向两个块多播 5 维张量的一块"
  },
  "knowledge_points": [
    "通过带填充的轴步长保留各轴. 从 (0, 1, 1, 1, 1) 加载 16 个 float, 核对全局偏移 2720 开始的元素.掩码 0b11 指定的两个线程块分别等待屏障并校验各自的副本."
  ],
  "prerequisites": [
    "cute.cluster.tma_multicast_4d",
    "cute.tma.load_5d",
    "cute.arch.arrive_and_expect_tx"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "两个多播目的块各启动一个 warp."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

using namespace cute;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

__global__ void probe(CUTE_GRID_CONSTANT TmaDescriptor const map) {
    alignas(128) __shared__ float scratch[16];
    __shared__ uint64_t barrier;
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, sizeof(scratch));
    }
    cluster_sync();
    if (threadIdx.x == 0 && block_rank_in_cluster() == 0) {
        constexpr auto hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
        SM90_TMA_LOAD_MULTICAST_5D::copy(&map, &barrier, 0b11, hint, scratch, 0, 1, 1, 1, 1);
    }
    Barrier::wait(&barrier, 0);
    if (threadIdx.x < 16) assert(scratch[threadIdx.x] == 2721 + threadIdx.x);
    cluster_sync();
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 2736 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 2736; ++i) data[i] = i + 1;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_16{}, _2{}, _2{}, _2{}, _2{}), make_stride(_1{}, 32, 128, 512, 2048)));
    auto tile = make_shape(_16{}, _1{}, _1{}, _1{}, _1{});
    auto atom = make_tma_atom(SM90_TMA_LOAD{}, g, make_layout(tile), tile);
    auto map = *atom.get_tma_descriptor();
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto launch = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe), map);
    assert(launch == cutlass::Status::kSuccess);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
