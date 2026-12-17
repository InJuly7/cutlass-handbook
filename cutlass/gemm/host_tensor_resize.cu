/* demo-meta
{
  "id": "cutlass.gemm.host_tensor_resize",
  "learned": false,
  "title": "HostTensor::resize · 在已有容量内调整逻辑范围",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "HostTensor::resize": "在已有容量内调整逻辑范围"
  },
  "knowledge_points": [
    "缩小尺寸时复用原缓冲。扩大到容量外时，按给定带填充的行距调整所需容量。"
  ],
  "prerequisites": [
    "cutlass.gemm.host_tensor",
    "cutlass.gemm.host_data",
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
    HostTensor tensor({4, 5}, false);
    int* initial = tensor.host_data();
    initial[4] = 29;
    tensor.HostTensor::resize({2, 3}, false);
    assert(tensor.host_data() == initial && tensor.capacity() == 20);
    assert(tensor.size() == 6 && tensor.host_data()[4] == 29);
    tensor.HostTensor::resize({5, 4}, Row(8), false);
    assert(tensor.size() == 40 && tensor.capacity() == 40);
    assert(tensor.device_data() == nullptr);
}
