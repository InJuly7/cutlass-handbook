/* demo-meta
{
  "id": "cutlass.runtime.device_memory_copy_to_device",
  "learned": false,
  "title": "cutlass::device_memory::copy_to_device · 按元素复制到设备地址",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::device_memory::copy_to_device": "由主机指针向设备指针复制元素。"
  },
  "knowledge_points": [
    "显式给出两个元素时，更新从目标偏移 1 开始的区间。省略计数时，单独更新一个元素。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation_copy_from_host",
    "cutlass.runtime.device_memory_copy_to_host"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    using DeviceAllocation = cutlass::DeviceAllocation<int>;
    DeviceAllocation buffer(5);
    const int sentinels[] = {-1, -1, -1, -1, -1};
    buffer.DeviceAllocation::copy_from_host(sentinels);

    const int input[] = {7, 11};
    cutlass::device_memory::copy_to_device(buffer.get() + 1, input, 2);
    cutlass::device_memory::copy_to_device(buffer.get() + 3, input);
    int result[5]{};
    cutlass::device_memory::copy_to_host(result, buffer.get(), 5);
    assert(result[0] == -1 && result[1] == 7 && result[2] == 11);
    assert(result[3] == 7 && result[4] == -1);
}
