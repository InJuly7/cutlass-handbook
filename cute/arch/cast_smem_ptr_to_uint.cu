/* demo-meta
{
  "id": "cute.arch.cast_smem_ptr_to_uint",
  "learned": false,
  "title": "cast_smem_ptr_to_uint · 取得共享内存地址空间中的字节地址",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cast_smem_ptr_to_uint": "为设备指令把共享存储的通用指针转换为 32 位地址."
  },
  "knowledge_points": [
    "核对相邻 uint32_t 地址相差 4 字节, 并与 CUDA 的共享地址转换结果一致."
  ],
  "prerequisites": [
    "cute.tensor.make_smem_ptr"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cute/arch/util.hpp>

__global__ void probe() {
    __shared__ uint32_t values[32];
    int lane = threadIdx.x;
    uint32_t base = cute::cast_smem_ptr_to_uint(values);
    uint32_t addr = cute::cast_smem_ptr_to_uint(&values[lane]);
    assert(addr - base == lane * sizeof(values[0]));
    assert(addr == __cvta_generic_to_shared(&values[lane]));
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
