/* demo-meta
{
  "id": "cute.cluster.cluster_launch",
  "learned": false,
  "title": "launch_kernel_on_cluster · 按集群配置提交 kernel",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "launch_kernel_on_cluster": "将集群形状随启动参数一同传给运行时. 返回状态后, 同步处检查设备执行结果."
  },
  "knowledge_points": [
    "最小示例提交一个由两个块组成的集群, 两块各运行 32 个线程."
  ],
  "prerequisites": [
    "cute.cluster.cluster_launch_params",
    "cutlass.gemm.status"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

__global__ void probe() {
    assert(blockDim.x == 32 && gridDim.x == 2);
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(status == cutlass::Status::kSuccess);
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
