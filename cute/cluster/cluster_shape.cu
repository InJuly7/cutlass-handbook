/* demo-meta
{
  "id": "cute.cluster.cluster_shape",
  "learned": false,
  "title": "cute::cluster_shape · 读取 cluster 各轴的 CTA 数",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::cluster_shape": "从设备端读取当前 cluster 的三维形状."
  },
  "knowledge_points": [
    "在相同网格里分别启动 2×2 和 1×2 两种 cluster, 核对每个 CTA 都能读回对应的局部形状."
  ],
  "prerequisites": [
    "cute.cluster.block_id_in_cluster"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <initializer_list>
#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/cluster_launch.hpp>

__global__ void probe(dim3 expected) {
    auto actual = cute::cluster_shape();
    assert(actual.x == expected.x && actual.y == expected.y && actual.z == expected.z);
}

int main() {
    for (auto cluster : {dim3(2, 2), dim3(1, 2)}) {
        cutlass::ClusterLaunchParams params{dim3(4, 2), dim3(32), cluster};
        auto result = cutlass::launch_kernel_on_cluster(
            params, reinterpret_cast<void const*>(&probe), cluster);
        assert(result == cutlass::Status::kSuccess);
        auto status_value = cudaDeviceSynchronize();
        assert(status_value == cudaSuccess);
    }
}
