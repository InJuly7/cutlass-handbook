/* demo-meta
{
  "id": "cutlass.gemm.device_data",
  "learned": false,
  "title": "device_data · 取得设备副本的起始指针",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device_data": "取得设备副本的起始指针."
  },
  "knowledge_points": [
    "设备地址与主机副本不同. 不在主机上解引用设备指针."
  ],
  "prerequisites": [
    "cutlass.gemm.host_data"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/host_tensor.h>

int main() {
    cutlass::HostTensor<int, cutlass::layout::RowMajor> x({1, 1});
    assert(x.device_data() != nullptr);
    assert(x.device_data() != x.host_data());
}
