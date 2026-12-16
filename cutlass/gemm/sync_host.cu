/* demo-meta
{
  "id": "cutlass.gemm.sync_host",
  "learned": false,
  "title": "sync_host · 从设备恢复主机副本",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sync_host": "将设备内容复制到主机缓冲区."
  },
  "knowledge_points": [
    "同步到设备后将主机副本改成 0, 再从设备同步回来得到 9."
  ],
  "prerequisites": [
    "cutlass.gemm.sync_device"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/host_tensor.h>

int main() {
    cutlass::HostTensor<int, cutlass::layout::RowMajor> x({1, 1});
    x.host_data()[0] = 9;
    x.sync_device();
    x.host_data()[0] = 0;
    x.sync_host();
    assert(x.host_data()[0] == 9);
}
