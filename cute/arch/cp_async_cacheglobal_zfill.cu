/* demo-meta
{
  "id": "cute.arch.cp_async_cacheglobal_zfill",
  "learned": false,
  "title": "SM80_CP_ASYNC_CACHEGLOBAL_ZFILL - 在无效载入位置补零",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_CP_ASYNC_CACHEGLOBAL_ZFILL": "用同一条 16 字节异步指令选择读取源向量或向共享内存写零."
  },
  "knowledge_points": [
    "源数据始终非零, 共享目的预填哨兵. 等待异步组后, 偶数 lane 读到输入, 奇数 lane 读到四个零."
  ],
  "prerequisites": [
    "cute.arch.cp_async",
    "cute.arch.cp_async_cacheglobal"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm80.hpp>

__global__ void verify(int4 const* src) {
    __shared__ int4 slot[32];
    int lane = threadIdx.x;
    slot[lane] = make_int4(-1, -1, -1, -1);
    __syncwarp();
    bool valid = lane % 2 == 0;
    cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<int4>::copy(src[lane], slot[lane], valid);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    int4 got = slot[lane];
    int base = lane * 4;
    assert(got.x == (valid ? base + 1 : 0));
    assert(got.y == (valid ? base + 2 : 0));
    assert(got.z == (valid ? base + 3 : 0));
    assert(got.w == (valid ? base + 4 : 0));
}

int main() {
    int4* src;
    auto status = cudaMallocManaged(&src, 32 * sizeof(int4));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) src[i] = make_int4(4*i+1, 4*i+2, 4*i+3, 4*i+4);
    verify<<<1, 32>>>(src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
