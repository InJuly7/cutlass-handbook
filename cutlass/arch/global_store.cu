/* demo-meta
{
  "id": "cutlass.arch.global_store",
  "learned": false,
  "title": "cutlass::arch::global_store · 按谓词写入全局内存",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::global_store": "以对象类型和字节数指定全局写入宽度. 谓词为假时不修改目标."
  },
  "knowledge_points": [
    "给输出预填原值, 再由一个 warp 的偶数 lane 写回并核对保留值."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cutlass/arch/memory.h>
#include <cutlass/util/device_memory.h>

__global__ void store_even(unsigned* output) {
    unsigned lane = threadIdx.x;
    unsigned value = lane + 1;
    cutlass::arch::global_store<unsigned, sizeof(unsigned)>(value, output + lane, lane % 2 == 0);
}

int main() {
    unsigned values[32]{};
    cutlass::DeviceAllocation<unsigned> output(32);
    auto upload = cudaMemcpy(output.get(), values, sizeof(values), cudaMemcpyHostToDevice);
    assert(upload == cudaSuccess);
    store_even<<<1, 32>>>(output.get());
    auto download = cudaMemcpy(values, output.get(), sizeof(values), cudaMemcpyDeviceToHost);
    assert(download == cudaSuccess);
    for (unsigned lane = 0; lane < 32; ++lane)
        assert(values[lane] == (lane % 2 == 0 ? lane + 1 : 0));
}
