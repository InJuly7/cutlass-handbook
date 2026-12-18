/* demo-meta
{
  "id": "cute.cluster.cluster_rank",
  "learned": false,
  "title": "block_rank_in_cluster · 读取当前块在集群内的编号",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "block_rank_in_cluster": "返回块在所属集群内的线性序号."
  },
  "knowledge_points": [
    "只有一个包含两块的集群, 其编号是 0 和 1."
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
    assert(block_rank_in_cluster() == blockIdx.x);
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(status == cutlass::Status::kSuccess);
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
