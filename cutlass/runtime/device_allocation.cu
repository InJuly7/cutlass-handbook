/* demo-meta
{
  "id": "cutlass.runtime.device_allocation",
  "learned": false,
  "title": "DeviceAllocation - 持有可重置的设备存储",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation": "为固定元素类型管理 CUDA 设备内存所有权."
  },
  "knowledge_points": [
    "在主机创建持有 4 个设备元素的对象, 离开作用域会自动释放; 查询, 重置操作在后续成员实验."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    {
        cutlass::DeviceAllocation<int> buffer(4);
    }
    assert(cudaGetLastError() == cudaSuccess);
}
