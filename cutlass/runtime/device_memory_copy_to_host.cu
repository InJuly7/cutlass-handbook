/* demo-meta
{
  "id": "cutlass.runtime.device_memory_copy_to_host",
  "learned": false,
  "title": "device_memory::copy_to_host · 用裸指针复制到主机",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device_memory::copy_to_host": "用裸指针复制到主机"
  },
  "knowledge_points": [
    "显式给出设备起始地址和元素数，把数组中间一段写到主机且保留两端的哨兵。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    using DeviceAllocation = cutlass::DeviceAllocation<int>;
    DeviceAllocation input(4);
    const int values[] = {2, 4, 8, 16};
    auto status = cudaMemcpy(input.get(), values, sizeof(values), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    int output[] = {-1, -1, -1, -1};
    cutlass::device_memory::copy_to_host(output + 1, input.get() + 1, 2);
    assert(output[0] == -1 && output[1] == 4 && output[2] == 8 && output[3] == -1);
}
