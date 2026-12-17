/* demo-meta
{
  "id": "cutlass.runtime.block_compare_equal",
  "learned": false,
  "title": "BlockCompareEqual · 验证设备缓冲区的逐位相等",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockCompareEqual": "比较两个设备地址指定的连续元素范围, 返回逐位比较结果."
  },
  "knowledge_points": [
    "相同输入返回 true. 只改最后一项后返回 false."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/reference/device/tensor_compare.h>

using namespace cute;

int main() {
    int h[] = {3, 5, 7};
    cutlass::DeviceAllocation<int> x(3), y(3);
    auto status = cudaMemcpy(x.get(), h, sizeof(h), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    status = cudaMemcpy(y.get(), h, sizeof(h), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    bool same = cutlass::reference::device::BlockCompareEqual(x.get(), y.get(), 3);
    assert(same);
    h[2] = 11;
    status = cudaMemcpy(y.get(), h, sizeof(h), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    same = cutlass::reference::device::BlockCompareEqual(x.get(), y.get(), 3);
    assert(!same);
}
