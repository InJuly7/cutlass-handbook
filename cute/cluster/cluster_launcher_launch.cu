/* demo-meta
{
  "id": "cute.cluster.cluster_launcher_launch",
  "learned": false,
  "title": "cutlass::ClusterLauncher::launch - 显式提交集群 kernel 参数",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::ClusterLauncher::launch": "用宿主端参数地址数组提交 CUDA kernel, 并指定 grid, block, cluster 与流."
  },
  "knowledge_points": [
    "由包含两个 block 的集群写出参数与 block 编号, 核对传入的标量与指针."
  ],
  "prerequisites": [
    "cute.cluster.cluster_launch",
    "cutlass.runtime.device_allocation",
    "cutlass.runtime.device_allocation_get"
  ]
}
*/
#include <cassert>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/util/device_memory.h>

__global__ void report(int* values, int base) {
    if (threadIdx.x == 0) values[blockIdx.x] = base + int(blockIdx.x);
}

int main() {
    cutlass::DeviceAllocation<int> result(2);
    auto dev = result.get();
    int base = 23;
    void* args[]{&dev, &base};
    auto status = cutlass::ClusterLauncher::launch(dim3(2), dim3(2), dim3(32), 0,
        nullptr, reinterpret_cast<void const*>(&report), args);
    assert(status == cutlass::Status::kSuccess);
    int actual[2]{};
    auto copied = cudaMemcpy(actual, dev, sizeof(actual), cudaMemcpyDeviceToHost);
    assert(copied == cudaSuccess);
    assert(actual[0] == 23 && actual[1] == 24);
}
