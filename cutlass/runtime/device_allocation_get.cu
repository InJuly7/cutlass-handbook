/* demo-meta
{
  "id": "cutlass.runtime.device_allocation_get",
  "learned": false,
  "title": "DeviceAllocation::get - 取出设备存储地址",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DeviceAllocation::get": "取出当前设备分配的原始指针, 不转移所有权."
  },
  "knowledge_points": [
    "把原始指针交给 warp kernel 写入 32 个元素, 主机复制并核对."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cutlass/util/device_memory.h>

using DeviceAllocation = cutlass::DeviceAllocation<int>;

__global__ void initialize(int* values) {
    values[threadIdx.x] = int(threadIdx.x) + 3;
}

int main() {
    DeviceAllocation buffer(32);
    auto* device = buffer.get();
    static_assert(std::is_same_v<decltype(&DeviceAllocation::get), int* (DeviceAllocation::*)() const>);
    assert(device != nullptr);
    initialize<<<1, 32>>>(device);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    int values[32]{};
    assert(cudaMemcpy(values, device, sizeof(values), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(values[i] == i + 3);
}
