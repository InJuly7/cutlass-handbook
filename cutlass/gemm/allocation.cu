/* demo-meta
{
  "id": "cutlass.gemm.allocation",
  "learned": false,
  "title": "device_memory::allocation · 按元素数量申请设备存储",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device_memory::allocation": "在对象生存期内持有设备存储, 析构时释放"
  },
  "knowledge_points": [
    "申请 4 个 int. get() 提供设备指针, count 为元素数."
  ],
  "prerequisites": [
    "cutlass.gemm.get_workspace_size"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

int main() {
    cutlass::device_memory::allocation<int> data(4);
    assert(data.get() != nullptr);
    assert(data.size() == 4);
}
