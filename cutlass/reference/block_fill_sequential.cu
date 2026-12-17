/* demo-meta
{
  "id": "cutlass.reference.block_fill_sequential",
  "learned": false,
  "title": "BlockFillSequential · 在设备缓冲区生成等差数列",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockFillSequential": "参数按增量、初值的顺序给出. 生成连续区间中的元素."
  },
  "knowledge_points": [
    "从 7 开始每项加 3, 得到 7,10,13,16."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/reference/device/tensor_fill.h>

using namespace cute;

int main() {
    cutlass::DeviceAllocation<int> x(4);
    cutlass::reference::device::BlockFillSequential(x.get(), 4, 3, 7);
    int host[4]{};
    auto status = cudaMemcpy(host, x.get(), sizeof(host), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess);
    for (int i = 0; i < 4; ++i) assert(host[i] == 7 + i*3);
}
