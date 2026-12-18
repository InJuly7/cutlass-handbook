/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_reset",
  "learned": false,
  "title": "DeviceAllocation::reset - 替换或释放设备缓冲区",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::reset": "传入新大小时重新分配, 省略大小时释放."
  },
  "knowledge_points": [
    "从 4 个元素重置到 8 个元素, 再释放并查询空指针, 零大小."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation_get",
    "cutlass.runtime.device_allocation_size"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/util/device_memory.h>

using DeviceAllocation = cutlass::DeviceAllocation<int>;

int main() {
    DeviceAllocation buffer(4);
    buffer.reset(8);
    assert(buffer.get() != nullptr && buffer.size() == 8);
    buffer.reset();
    assert(buffer.get() == nullptr && buffer.size() == 0);
}
