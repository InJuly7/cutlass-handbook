/* demo-meta
{
  "id": "cutlass.runtime.copy_device_to_device",
  "learned": false,
  "title": "cutlass::device_memory::copy_device_to_device · 按元素数复制设备缓冲区",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::device_memory::copy_device_to_device": "把指定数量的元素从一个设备地址复制到另一设备地址，可传入缓冲区内部的有效地址。"
  },
  "knowledge_points": [
    "源第 2、3 个整数覆盖目标第 2、3 个整数，目标首尾保留原值。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/util/device_memory.h>

int main() {
    int input[4]{1, 2, 3, 4};
    int output[4]{7, 7, 7, 7};
    cutlass::DeviceAllocation<int> src(4), dst(4);
    auto src_status = cudaMemcpy(src.get(), input, sizeof(input), cudaMemcpyHostToDevice);
    auto dst_status = cudaMemcpy(dst.get(), output, sizeof(output), cudaMemcpyHostToDevice);
    assert(src_status == cudaSuccess && dst_status == cudaSuccess);

    cutlass::device_memory::copy_device_to_device(dst.get() + 1, src.get() + 1, 2);
    auto status = cudaMemcpy(output, dst.get(), sizeof(output), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess);
    assert(output[0] == 7 && output[1] == 2 && output[2] == 3 && output[3] == 7);
}
