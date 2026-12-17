/* demo-meta
{
  "id": "cutlass.gemm.host_tensor_reset",
  "learned": false,
  "title": "HostTensor::reset · 重新建立张量形状和存储",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "HostTensor::reset": "重新建立张量形状和存储"
  },
  "knowledge_points": [
    "以显式行距建立存储，再重置为紧密布局并释放之前的逻辑容量。无参形式清空张量。"
  ],
  "prerequisites": [
    "cutlass.gemm.host_tensor",
    "cutlass.gemm.device_data"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/host_tensor.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using HostTensor = cutlass::HostTensor<int, Row>;
    HostTensor tensor;
    tensor.HostTensor::reset({3, 2}, Row(5), false);
    assert(tensor.size() == 15 && tensor.capacity() == 15);
    tensor.HostTensor::reset({2, 3}, false);
    assert(tensor.size() == 6 && tensor.capacity() == 6);
    assert(tensor.device_data() == nullptr);
    tensor.HostTensor::reset();
    assert(tensor.size() == 0 && tensor.capacity() == 0);
}
