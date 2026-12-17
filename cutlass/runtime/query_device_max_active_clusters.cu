/* demo-meta
{
  "id": "cutlass.runtime.query_device_max_active_clusters",
  "learned": false,
  "title": "KernelHardwareInfo::query_device_max_active_clusters · 查询集群的并发上限",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "primitives": {
    "KernelHardwareInfo::query_device_max_active_clusters": "以集群形状、block 线程数和内核入口查询同一设备上可并存的最大集群数。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "用同一个单 warp 内核查询一块和两块组成的集群，核对结果均为正且双块集群的上限不超过单块集群。"
  ],
  "prerequisites": [
    "cutlass.runtime.kernel_info"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/kernel_hardware_info.h>

__global__ void one_warp(int* lanes) {
    lanes[threadIdx.x] = threadIdx.x;
}

int main() {
    using KernelHardwareInfo = cutlass::KernelHardwareInfo;
    const auto kernel = reinterpret_cast<void const*>(one_warp);
    const int separate = KernelHardwareInfo::query_device_max_active_clusters(dim3(1, 1, 1), 32, kernel);
    const int paired = KernelHardwareInfo::query_device_max_active_clusters(dim3(2, 1, 1), 32, kernel);
    assert(separate > 0 && paired > 0 && paired <= separate);
}
