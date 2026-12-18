/* demo-meta
{
  "id": "cute.arch.cp_async_cacheglobal",
  "learned": false,
  "title": "SM80_CP_ASYNC_CACHEGLOBAL - 一次异步复制 16 字节",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_CP_ASYNC_CACHEGLOBAL": "以 .cg 缓存策略从全局内存异步搬到共享内存. 该操作要求单次访问为 16 字节."
  },
  "knowledge_points": [
    "每个线程复制一个 int4, 提交并等待自己的组后读回. 验证四个分量, 不测缓存命中率."
  ],
  "prerequisites": [
    "cute.arch.cp_async_wait",
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void move(int4 const* src, int4* dst) {
    __shared__ int4 tile[32];
    int i = threadIdx.x;
    SM80_CP_ASYNC_CACHEGLOBAL<int4>::copy(src[i], tile[i]);
    cp_async_fence();
    cp_async_wait<0>();
    dst[i] = tile[i];
}

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    int4 *src, *dst;
    check(cudaMallocManaged(&src, 32 * sizeof(int4)));
    check(cudaMallocManaged(&dst, 32 * sizeof(int4)));
    for (int i = 0; i < 32; ++i) src[i] = make_int4(i, i+1, i+2, i+3);
    move<<<1, 32>>>(src, dst);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 32; ++i)
        assert(dst[i].x == i && dst[i].y == i+1 && dst[i].z == i+2 && dst[i].w == i+3);
    check(cudaFree(src));
    check(cudaFree(dst));
}
