/* demo-meta
{
  "id": "cute.cluster.pipeline_init_arrive_relaxed",
  "learned": false,
  "title": "pipeline_init_arrive_relaxed · 开始等待流水线初始化同步",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "pipeline_init_arrive_relaxed": "开始等待流水线初始化同步"
  },
  "knowledge_points": [
    "分别运行单 CTA 与双 CTA 集群. 发布共享屏障初始化并调用 arrive. 同步完成后验证本地或对端到达能翻转屏障相位."
  ],
  "prerequisites": [
    "cute.cluster.cluster_sync",
    "cute.cluster.cluster_rank",
    "cute.cluster.cluster_launch",
    "cute.cluster.cluster_wait",
    "cutlass.pipeline.cluster_barrier"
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
    if (gridDim.x > 1) cute::cluster_wait();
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
