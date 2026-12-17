/* demo-meta
{
  "id": "cutlass.runtime.block_compare_relatively_equal",
  "learned": false,
  "title": "BlockCompareRelativelyEqual · 按容差比较设备缓冲区",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockCompareRelativelyEqual": "比较两个连续设备缓冲区. 浮点差值由 epsilon 与元素量级决定, 接近零时使用 nonzero_floor."
  },
  "knowledge_points": [
    "验证轻微扰动的非零元素与近零元素均可通过, 只增大近零误差后比较失败."
  ],
  "prerequisites": [
    "cutlass.runtime.block_compare_equal"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/reference/device/tensor_compare.h>

int main() {
    float expected[] = {0.0f, 100.0f};
    float actual[] = {0.00005f, 100.5f};
    cutlass::DeviceAllocation<float> x(2), y(2);
    auto status = cudaMemcpy(x.get(), expected, sizeof(expected), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    status = cudaMemcpy(y.get(), actual, sizeof(actual), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    bool close = cutlass::reference::device::BlockCompareRelativelyEqual(
        x.get(), y.get(), 2, 0.01f, 0.01f, 1, 32);
    assert(close);
    actual[0] = 0.001f;
    status = cudaMemcpy(y.get(), actual, sizeof(actual), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    close = cutlass::reference::device::BlockCompareRelativelyEqual(
        x.get(), y.get(), 2, 0.01f, 0.01f, 1, 32);
    assert(!close);
}
