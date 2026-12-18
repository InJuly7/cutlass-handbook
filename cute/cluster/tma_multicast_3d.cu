/* demo-meta
{
  "id": "cute.cluster.tma_multicast_3d",
  "learned": false,
  "title": "SM90_TMA_LOAD_MULTICAST_3D - 把 3 维 tile 送到两个线程块",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_LOAD_MULTICAST_3D": "按掩码选择目的线程块. 同一次复制向每个被选块的共享内存写入一份 tile."
  },
  "knowledge_points": [
    "仅 rank 0 发出指令, 掩码 0b11 选择两个块. 两个块分别等待自身屏障, 并核对坐标 (0, 2, 1) 的 16 个元素."
  ],
  "prerequisites": [
    "cute.tma.load_3d",
    "cute.tma.multicast",
    "cute.cluster.cluster_rank",
    "cute.cluster.cluster_sync",
    "cute.cluster.tma_multicast_2d",
    "cute.arch.arrive_and_expect_tx"
  ],
  "warp_reason": "多播目的地址分布在两个线程块, 每个块只启动一个 warp."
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
        SM90_TMA_LOAD_MULTICAST_3D::copy(&map, &barrier, 0b11, hint, scratch, 0, 2, 1);
    }
    Barrier::wait(&barrier, 0);
    if (threadIdx.x < 16) assert(scratch[threadIdx.x] == 49 + threadIdx.x);
    cluster_sync();
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 64 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 64; ++i) data[i] = i + 1;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_8{}, _4{}, _2{}), make_stride(_1{}, 8, 32)));
    auto tile = make_shape(_8{}, _2{}, _1{});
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
