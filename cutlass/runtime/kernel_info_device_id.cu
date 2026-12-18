/* demo-meta
{
  "id": "cutlass.runtime.kernel_info_device_id",
  "learned": false,
  "title": "KernelHardwareInfo::device_id - 记录 GPU 的设备编号",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelHardwareInfo::device_id": "记录 GPU 的设备编号."
  },
  "knowledge_points": [
    "记录 GPU 的设备编号, 对照 CUDA runtime 的结果."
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
    int device = -1;
    assert(cudaGetDevice(&device) == cudaSuccess);
    KernelHardwareInfo info{};
    info.device_id = device;
    assert(info.device_id == device);
    static_assert(std::is_member_object_pointer_v<decltype(&KernelHardwareInfo::device_id)>);
}
