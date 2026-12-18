/* demo-meta
{
  "id": "cute.cluster.block_id_in_cluster",
  "learned": false,
  "title": "block_id_in_cluster · 读取集群内的三维块坐标",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "block_id_in_cluster": "以 dim3 返回当前 CTA 在所属 cluster 内的相对坐标."
  },
  "knowledge_points": [
    "4×2 网格分成两个 2×2 集群, 验证坐标在每个集群内从零重新开始."
  ],
  "prerequisites": [
    "cute.cluster.cluster_rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>

__global__ void probe() {
    auto coord = cute::block_id_in_cluster();
    assert(coord.x == blockIdx.x % 2);
    assert(coord.y == blockIdx.y && coord.z == 0);
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(4,2), dim3(32), dim3(2,2)};
    auto result = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(result == cutlass::Status::kSuccess);
    auto status_value = cudaDeviceSynchronize();
    assert(status_value == cudaSuccess);
}
