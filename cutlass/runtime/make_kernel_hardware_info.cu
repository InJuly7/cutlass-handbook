/* demo-meta
{
  "id": "cutlass.runtime.make_kernel_hardware_info",
  "learned": false,
  "title": "KernelHardwareInfo::make_kernel_hardware_info · 按内核配置组装硬件信息",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "primitives": {
    "KernelHardwareInfo::make_kernel_hardware_info": "按当前设备和内核的 cluster 配置构造硬件信息。传入零时查询对应的 SM 数或集群占用上限。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "核对自动查询得到的 SM 数和正数集群上限，再传入明确计数并核对返回值。"
  ],
  "prerequisites": [
    "cutlass.runtime.query_device_max_active_clusters",
    "cutlass.runtime.device_kernel",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/kernel_hardware_info.h>

struct OneWarp {
    using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
    static constexpr int MaxThreadsPerBlock = 32;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    struct Params {};
    __device__ void operator()(const Params&, char*) const {}
};

int main() {
    int device = -1;
    int sm_count = 0;
    assert(cudaGetDevice(&device) == cudaSuccess);
    assert(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess);

    const auto queried = cutlass::KernelHardwareInfo::make_kernel_hardware_info<OneWarp>(device);
    assert(queried.device_id == device && queried.sm_count == sm_count);
    assert(queried.max_active_clusters > 0);

    const auto supplied = cutlass::KernelHardwareInfo::make_kernel_hardware_info<OneWarp>(device, 2, 1);
    assert(supplied.device_id == device && supplied.sm_count == 2 && supplied.max_active_clusters == 1);
}
