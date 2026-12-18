/* demo-meta
{
  "id": "cute.cluster.cluster_sync",
  "learned": false,
  "title": "cluster_sync - 同步集群内的块",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cluster_sync": "等待同一集群的所有块都到达."
  },
  "knowledge_points": [
    "由 2 个块组成的集群中的所有线程都参与. 主机等待同步成功."
  ],
  "prerequisites": [
    "cute.cluster.cluster_launch"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

__global__ void probe() {
    cluster_sync();
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(status == cutlass::Status::kSuccess);
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
