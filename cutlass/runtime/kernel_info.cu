/* demo-meta
{
  "id": "cutlass.runtime.kernel_info",
  "learned": false,
  "title": "KernelHardwareInfo · 读取设备的 SM 数量",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelHardwareInfo": "保存传给设备调度器的设备编号和 SM 数量. 提供查询当前设备属性的入口."
  },
  "knowledge_points": [
    "从 CUDA 查询设备编号, 两种入口返回相同的 SM 数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/kernel_hardware_info.h>

using namespace cute;

int main() {
    int device = -1;
    int sm_count = 0;
    auto status = cudaGetDevice(&device);
    assert(status == cudaSuccess);
    status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    assert(status == cudaSuccess && sm_count > 0);
    cutlass::KernelHardwareInfo info{};
    info.device_id = device;
    info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
    assert(info.sm_count == sm_count);
}
