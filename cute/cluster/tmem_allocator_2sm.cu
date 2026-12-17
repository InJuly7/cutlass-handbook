/* demo-meta
{
  "id": "cute.cluster.tmem_allocator_2sm",
  "learned": false,
  "title": "Allocator2Sm · 分配和释放 2 SM 的 TMEM 列",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "Allocator2Sm": "由相邻两个 CTA 中编号相同的 warp 配对分配 TMEM."
  },
  "knowledge_points": [
    "分配 32 列. 获取写入共享内存的地址, 核对列对齐, 然后交回分配许可并释放同一段列."
  ],
  "prerequisites": [
    "cute.tensor.make_tmem_ptr",
    "cute.arch.tmem_allocator_1sm",
    "cute.cluster.cluster_sync",
    "cute.cluster.cluster_launch"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/cluster_launch.hpp>

__global__ void probe() {
    __shared__ uint32_t base;
    cute::TMEM::Allocator2Sm allocator;
    constexpr int columns = 32;
    allocator.allocate(columns, &base);
    __syncwarp();
    assert(base % columns == 0);
    cute::cluster_sync();
    allocator.release_allocation_lock();
    allocator.free(base, columns);
}

int main() {
    cutlass::ClusterLaunchParams config{dim3(2), dim3(32), dim3(2)};
    auto launched = cutlass::launch_kernel_on_cluster(config, reinterpret_cast<void const*>(&probe));
    assert(launched == cutlass::Status::kSuccess);
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
