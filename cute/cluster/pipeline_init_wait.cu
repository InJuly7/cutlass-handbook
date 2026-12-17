/* demo-meta
{
  "id": "cute.cluster.pipeline_init_wait",
  "learned": false,
  "title": "pipeline_init_wait · 等待流水线初始化同步完成",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "pipeline_init_wait": "等待流水线初始化同步完成"
  },
  "knowledge_points": [
    "对单 CTA 使用块级同步, 双 CTA 则等待先前发出的集群 arrive. 以本地或对端屏障的到达与等待验证初始化已经发布."
  ],
  "prerequisites": [
    "cute.cluster.pipeline_init_arrive_relaxed"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "双 CTA 路径的每个线程块只启动一个 warp."
}
*/
#include <cassert>
#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/arch/barrier.h>

__global__ void verify() {
    using Barrier = cutlass::arch::ClusterBarrier;
    __shared__ uint64_t signal;
    unsigned cta = cute::block_rank_in_cluster();
    if (threadIdx.x == 0) {
        Barrier::init(&signal, 1);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    cutlass::pipeline_init_arrive_relaxed(gridDim.x);
    cutlass::pipeline_init_wait(gridDim.x);
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) Barrier::arrive(&signal);
        else Barrier::arrive(&signal, cta ^ 1u, true);
        Barrier::wait(&signal, 0);
    }
    cute::cluster_sync();
}

int main() {
    for (int blocks : {1, 2}) {
        cutlass::ClusterLaunchParams cfg{dim3(blocks), dim3(32), dim3(blocks)};
        auto launch = cutlass::launch_kernel_on_cluster(cfg, reinterpret_cast<void const*>(&verify));
        assert(launch == cutlass::Status::kSuccess);
        auto status = cudaDeviceSynchronize();
        assert(status == cudaSuccess);
    }
}
