/* demo-meta
{
  "id": "cutlass.gemm.sync_device",
  "learned": false,
  "title": "sync_device · 把主机副本复制到设备",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sync_device": "把主机副本复制到设备."
  },
  "knowledge_points": [
    "通过 CUDA 回读设备值, 确认同步后设备中保存了 9."
  ],
  "prerequisites": [
    "cutlass.gemm.device_data"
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
    int result = 0;
    auto status = cudaMemcpy(&result, x.device_data(), sizeof(int), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess && result == 9);
}
