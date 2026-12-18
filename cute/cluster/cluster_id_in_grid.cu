/* demo-meta
{
  "id": "cute.cluster.cluster_id_in_grid",
  "learned": false,
  "title": "cluster_id_in_grid - 读取网格中的集群坐标",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cluster_id_in_grid": "以 dim3 返回当前 CTA 所属 cluster 在 grid 中的坐标."
  },
  "knowledge_points": [
    "4x4 网格分成四个 2x2 集群, 验证同一集群中 CTA 返回相同坐标."
  ],
  "prerequisites": [
    "cute.cluster.block_id_in_cluster"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>

__global__ void probe() {
    auto coord = cute::cluster_id_in_grid();
    assert(coord.x == blockIdx.x / 2);
    assert(coord.y == blockIdx.y / 2 && coord.z == 0);
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(4,4), dim3(32), dim3(2,2)};
    auto result = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(result == cutlass::Status::kSuccess);
    auto status_value = cudaDeviceSynchronize();
    assert(status_value == cudaSuccess);
}
