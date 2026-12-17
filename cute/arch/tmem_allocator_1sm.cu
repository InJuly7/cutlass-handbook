/* demo-meta
{
  "id": "cute.arch.tmem_allocator_1sm",
  "learned": false,
  "title": "Allocator1Sm · 分配和释放 1 SM 的 TMEM 列",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "Allocator1Sm": "由一个完整 warp 执行单 CTA 的 TMEM 分配."
  },
  "knowledge_points": [
    "分配 32 列. 获取写入共享内存的地址, 核对列对齐, 然后交回分配许可并释放同一段列."
  ],
  "prerequisites": [
    "cute.tensor.make_tmem_ptr"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>


__global__ void probe() {
    __shared__ uint32_t base;
    cute::TMEM::Allocator1Sm allocator;
    constexpr int columns = 32;
    allocator.allocate(columns, &base);
    __syncwarp();
    assert(base % columns == 0);
    
    allocator.release_allocation_lock();
    allocator.free(base, columns);
}

int main() {
    probe<<<1, 32>>>();
    
    
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
