/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_copy_to_host",
  "learned": false,
  "title": "DeviceAllocation::copy_to_host · 从设备分配取回主机数据",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::copy_to_host": "从设备分配取回主机数据"
  },
  "knowledge_points": [
    "比较整个分配和指定元素数两种读回形式，检查部分读回保留主机缓冲的末尾。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation_copy_from_host"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    using DeviceAllocation = cutlass::DeviceAllocation<int>;
    DeviceAllocation buffer(4);
    const int values[] = {2, 4, 8, 16};
    buffer.DeviceAllocation::copy_from_host(values);
    int full[4]{};
    buffer.DeviceAllocation::copy_to_host(full);
    assert(full[0] == 2 && full[1] == 4 && full[2] == 8 && full[3] == 16);
    int prefix[] = {-1, -1, -1};
    buffer.DeviceAllocation::copy_to_host(prefix, 2);
    assert(prefix[0] == 2 && prefix[1] == 4 && prefix[2] == -1);
}
