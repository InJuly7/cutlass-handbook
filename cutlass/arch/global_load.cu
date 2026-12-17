/* demo-meta
{
  "id": "cutlass.arch.global_load",
  "learned": false,
  "title": "cutlass::arch::global_load · 按谓词读取全局内存",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::global_load": "以模板参数给出寄存器对象类型和访问字节数. 谓词为假时不读指针并保留目标值."
  },
  "knowledge_points": [
    "在一个 warp 中让偶数 lane 读取，奇数 lane 保留初始化值."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cutlass/arch/memory.h>
#include <cutlass/util/device_memory.h>

__global__ void load_even(unsigned const* input, unsigned* output) {
    unsigned lane = threadIdx.x;
    unsigned value = 99;
    cutlass::arch::global_load<unsigned, sizeof(unsigned)>(value, input + lane, lane % 2 == 0);
    output[lane] = value;
}

int main() {
    unsigned values[32]{};
    for (unsigned lane = 0; lane < 32; ++lane) values[lane] = lane + 1;
    cutlass::DeviceAllocation<unsigned> input(32), output(32);
    auto upload = cudaMemcpy(input.get(), values, sizeof(values), cudaMemcpyHostToDevice);
    assert(upload == cudaSuccess);
    load_even<<<1, 32>>>(input.get(), output.get());
    auto download = cudaMemcpy(values, output.get(), sizeof(values), cudaMemcpyDeviceToHost);
    assert(download == cudaSuccess);
    for (unsigned lane = 0; lane < 32; ++lane)
        assert(values[lane] == (lane % 2 == 0 ? lane + 1 : 99));
}
