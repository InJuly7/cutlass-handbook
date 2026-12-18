/* demo-meta
{
  "id": "cute.cluster.cluster_launch_params",
  "learned": false,
  "title": "ClusterLaunchParams - 描述线程块怎样组成集群",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterLaunchParams": "分别记录网格, 线程块与集群形状, 以及动态共享内存字节数."
  },
  "knowledge_points": [
    "网格沿 X 有 4 块, 每个集群包含 2 块. 每块仍只有一个 warp."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>

using namespace cute;

int main() {
    cutlass::ClusterLaunchParams params{dim3(4), dim3(32), dim3(2), 128};
    assert(params.grid_dims.x / params.cluster_dims.x == 2);
    assert(params.block_dims.x == 32 && params.smem_size_in_bytes == 128);
}
