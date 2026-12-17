/* demo-meta
{
  "id": "cute.cluster.set_block_rank",
  "learned": false,
  "title": "cute::set_block_rank · 映射到集群内指定 CTA 的共享地址",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "cute::set_block_rank": "把共享内存偏移映射到同一 cluster 内给定线性 rank 的 CTA。"
  },
  "knowledge_points": [
    "两个 CTA 各写一个共享值，再用对方的 rank 映射同一偏移并读回。两个块必须等到远程读取完成后才能退出。"
  ],
  "prerequisites": [
    "cute.arch.cast_smem_ptr_to_uint",
    "cute.cluster.cluster_rank",
    "cute.cluster.cluster_sync",
    "cute.cluster.cluster_launch",
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/util.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/util/device_memory.h>

__global__ void probe(int* output) {
    __shared__ int shared;
    auto cta_rank = cute::block_rank_in_cluster();
    if (threadIdx.x == 0)
        shared = int(cta_rank) + 41;
    cute::cluster_sync();
    if (threadIdx.x == 0) {
        auto local_addr = cute::cast_smem_ptr_to_uint(&shared);
        auto remote_addr = cute::set_block_rank(local_addr, cta_rank ^ 1u);
        int value;
        asm volatile("ld.shared::cluster.b32 %0, [%1];" : "=r"(value) : "r"(remote_addr) : "memory");
        output[cta_rank] = value;
    }
    cute::cluster_sync();
}

int main() {
    cutlass::DeviceAllocation<int> buffer(2);
    auto ptr = buffer.get();
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe), ptr);
    assert(status == cutlass::Status::kSuccess);
    int output[2]{};
    auto copied = cudaMemcpy(output, ptr, sizeof(output), cudaMemcpyDeviceToHost);
    assert(copied == cudaSuccess);
    assert(output[0] == 42 && output[1] == 41);
}
