/* demo-meta
{
  "id": "cutlass.runtime.device_allocation",
  "learned": false,
  "title": "DeviceAllocation · 持有可重置的设备存储",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation": "设备内存的所有权随对象生存期管理. reset 可以替换或释放缓冲区."
  },
  "knowledge_points": [
    "先分配 4 个元素, 重置为 8 个, 最后释放并核对空指针."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/device_memory.h>

using namespace cute;

int main() {
    cutlass::DeviceAllocation<int> buffer(4);
    assert(buffer.get() != nullptr && buffer.size() == 4);
    buffer.reset(8);
    assert(buffer.get() != nullptr && buffer.size() == 8);
    buffer.reset();
    assert(buffer.get() == nullptr && buffer.size() == 0);
}
