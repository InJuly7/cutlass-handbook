/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_copy_from_device",
  "learned": false,
  "title": "DeviceAllocation::copy_from_device · 从另一个设备地址复制",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::copy_from_device": "从另一个设备地址复制"
  },
  "knowledge_points": [
    "复制源设备数组中间的两个元素到目标前缀，保留目标最后一个元素。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation_copy_to_host"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    using DeviceAllocation = cutlass::DeviceAllocation<int>;
    DeviceAllocation source(4), destination(3);
    const int values[] = {2, 4, 8, 16};
    const int initial[] = {-1, -1, 73};
    source.DeviceAllocation::copy_from_host(values);
    destination.DeviceAllocation::copy_from_host(initial);
    destination.DeviceAllocation::copy_from_device(source.get() + 1, 2);
    int result[3]{};
    destination.DeviceAllocation::copy_to_host(result);
    assert(result[0] == 4 && result[1] == 8 && result[2] == 73);
}
