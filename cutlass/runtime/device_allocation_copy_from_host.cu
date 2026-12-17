/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_copy_from_host",
  "learned": false,
  "title": "DeviceAllocation::copy_from_host · 把主机数据装入设备分配",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::copy_from_host": "把主机数据装入设备分配"
  },
  "knowledge_points": [
    "省略计数时复制整个分配。传入计数时只更新设备缓冲的前缀，末尾保持原值。",
    "用设备指针数组构造分组 GEMM 常见的指针表，读回核对指针值和顺序。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation",
    "cutlass.runtime.device_memory_copy_to_host"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    using DeviceAllocation = cutlass::DeviceAllocation<int>;
    DeviceAllocation buffer(4);
    const int values[] = {3, 5, 7, 11};
    buffer.DeviceAllocation::copy_from_host(values);
    int result[4]{};
    cutlass::device_memory::copy_to_host(result, buffer.get(), 4);
    assert(result[0] == 3 && result[1] == 5 && result[2] == 7 && result[3] == 11);

    const int patch[] = {13, 17};
    buffer.DeviceAllocation::copy_from_host(patch, 2);
    cutlass::device_memory::copy_to_host(result, buffer.get(), 4);
    assert(result[0] == 13 && result[1] == 17 && result[2] == 7 && result[3] == 11);

    cutlass::DeviceAllocation<int const*> pointer_table(2);
    int const* const pointers[] = {buffer.get(), buffer.get() + 2};
    pointer_table.copy_from_host(pointers);
    int const* roundtrip[2]{};
    cutlass::device_memory::copy_to_host(roundtrip, pointer_table.get(), 2);
    assert(roundtrip[0] == pointers[0] && roundtrip[1] == pointers[1]);
}
