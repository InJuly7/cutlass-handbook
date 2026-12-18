/* demo-meta
{
  "id": "cutlass.runtime.kernel_info_sm_count",
  "learned": false,
  "title": "KernelHardwareInfo::sm_count - 记录当前设备的 SM 数",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelHardwareInfo::sm_count": "记录当前设备的 SM 数."
  },
  "knowledge_points": [
    "记录当前设备的 SM 数, 对照 CUDA runtime 的结果."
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
    KernelHardwareInfo info{};
    info.sm_count = count;
    assert(info.sm_count == count && info.sm_count > 0);
    static_assert(std::is_member_object_pointer_v<decltype(&KernelHardwareInfo::sm_count)>);
}
