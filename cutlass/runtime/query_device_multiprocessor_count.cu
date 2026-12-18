/* demo-meta
{
  "id": "cutlass.runtime.query_device_multiprocessor_count",
  "learned": false,
  "title": "KernelHardwareInfo::query_device_multiprocessor_count - 读取当前设备的 SM 数量",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelHardwareInfo::query_device_multiprocessor_count": "读取当前设备的 SM 数量."
  },
  "knowledge_points": [
    "读取当前设备的 SM 数量, 对照 CUDA runtime 的结果."
  ],
  "prerequisites": [
    "cutlass.runtime.kernel_info"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/kernel_hardware_info.h>

using KernelHardwareInfo = cutlass::KernelHardwareInfo;

int main() {
    int device = -1, count = 0;
    assert(cudaGetDevice(&device) == cudaSuccess);
    assert(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess);
    assert(KernelHardwareInfo::query_device_multiprocessor_count(device) == count);
}
