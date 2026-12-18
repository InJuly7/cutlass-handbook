/* demo-meta
{
  "id": "cute.cluster.cluster_arrive_relaxed",
  "learned": false,
  "title": "cluster_arrive_relaxed · 把集群到达与等待拆成两步",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cluster_arrive_relaxed": "发出集群屏障的到达信号. relaxed 形式不提供内存发布所需的顺序保证."
  },
  "knowledge_points": [
    "两个块各用一个 warp, 全体执行到达再等待. 本例只验证同步能完成, 不用 relaxed 到达验证其他块的数据可见性."
  ],
  "prerequisites": [
    "cute.cluster.cluster_wait"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

__global__ void probe() {
    cluster_arrive_relaxed();
    cluster_wait();
}

int main() {
    cutlass::ClusterLaunchParams params{dim3(2), dim3(32), dim3(2)};
    auto status = cutlass::launch_kernel_on_cluster(params, reinterpret_cast<void const*>(&probe));
    assert(status == cutlass::Status::kSuccess);
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
