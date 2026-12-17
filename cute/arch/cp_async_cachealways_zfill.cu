/* demo-meta
{
  "id": "cute.arch.cp_async_cachealways_zfill",
  "learned": false,
  "title": "SM80_CP_ASYNC_CACHEALWAYS_ZFILL · 在缓存全层级的异步加载中补零",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_CP_ASYNC_CACHEALWAYS_ZFILL": "在缓存全层级的异步加载中补零"
  },
  "knowledge_points": [
    "每 lane 请求 4 字节. 提交并等待异步组后, 偶数 lane 读到源值, 奇数 lane 的共享位置从哨兵变为零."
  ],
  "prerequisites": [
    "cute.arch.cp_async_cacheglobal_zfill"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm80.hpp>

__global__ void verify(unsigned const* src) {
    __shared__ unsigned slot[32];
    int lane = threadIdx.x;
    slot[lane] = 0xffffffffu;
    __syncwarp();
    bool valid = lane % 2 == 0;
    cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<unsigned>::copy(src[lane], slot[lane], valid);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    assert(slot[lane] == (valid ? unsigned(lane + 1) : 0u));
}

int main() {
    unsigned* src;
    auto status = cudaMallocManaged(&src, 32 * sizeof(unsigned));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) src[i] = i + 1;
    verify<<<1, 32>>>(src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
