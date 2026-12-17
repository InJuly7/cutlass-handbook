/* demo-meta
{
  "id": "cute.arch.cutlass_cp_async_zfill",
  "learned": false,
  "title": "cp_async_zfill · 按谓词加载或清零一个向量",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cp_async_zfill": "CUTLASS 低级接口以字节数和缓存策略为模板参数, 以谓词决定是否加载"
  },
  "knowledge_points": [
    "同一个 warp 验证两个路径. 当谓词为假, 原先非零的共享内存被整向量清零."
  ],
  "prerequisites": [
    "cute.arch.cp_async_cacheglobal_zfill",
    "cute.arch.cache_operation"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/memory_sm80.h>

__global__ void verify(int4 const* src) {
    __shared__ int4 shared[32];
    int lane = threadIdx.x;
    shared[lane] = make_int4(-1,-1,-1,-1);
    __syncwarp();
    bool valid = lane < 16;
    cutlass::arch::cp_async_zfill<16, cutlass::arch::CacheOperation::Global>(
        &shared[lane], &src[lane], valid);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    int value = valid ? lane + 1 : 0;
    assert(shared[lane].x == value && shared[lane].y == value);
    assert(shared[lane].z == value && shared[lane].w == value);
}

int main() {
    int4* src;
    auto status = cudaMallocManaged(&src, 32 * sizeof(int4));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) src[i] = make_int4(i+1,i+1,i+1,i+1);
    verify<<<1, 32>>>(src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
