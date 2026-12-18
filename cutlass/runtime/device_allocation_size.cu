/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_size",
  "learned": false,
  "title": "DeviceAllocation::size - 获取分配的元素数量",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::size": "返回缓冲区的逻辑元素数量."
  },
  "knowledge_points": [
    "分别分配 4 个 int 和 8 个 float, size 返回元素数."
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
    DeviceAllocation a(4);
    cutlass::DeviceAllocation<float> b(8);
    static_assert(std::is_same_v<decltype(&DeviceAllocation::size), size_t (DeviceAllocation::*)() const>);
    assert(a.size() == 4 && b.size() == 8);
}
