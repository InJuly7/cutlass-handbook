/* demo-meta
{
  "id": "cute.cluster.cluster_wait",
  "learned": false,
  "title": "cluster_wait - 等到已到达的集群屏障完成",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cluster_wait": "等待当前集群屏障到达阶段完成, 与同一轮的 arrive 配对."
  },
  "knowledge_points": [
    "两个 CTA 中的所有线程先发出 CUDA cluster 到达指令, 再调用 CuTe cluster_wait, 等待同相位完成. CUDA 到达指令在这里直接使用."
  ],
  "prerequisites": [
    "cute.cluster.cluster_sync",
    "cute.cluster.cluster_launch"
  ]
}
*/
#include <cassert>
#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/cluster_launch.hpp>

__global__ void probe() {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    cute::cluster_wait();
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(status == cutlass::Status::kSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
