/* demo-meta
{
  "id": "cute.arch.cp_async",
  "learned": false,
  "title": "组合 - 跨线程读取两组异步复制的结果",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "每个线程各提交两组. 等第一组后同步读取相邻线程的数据, 再排空第二组并逐项核对."
  ],
  "prerequisites": [
    "cute.arch.cp_async_wait",
    "cute.algorithm.copy",
    "cute.arch.cp_async_load"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void exchange(int4 const* src, int4* dst) {
    __shared__ int4 buffer[64];
    int t = threadIdx.x;
    using Load = SM80_CP_ASYNC_CACHEALWAYS<int4>;
    Load::copy(src[t], buffer[t]);
    cp_async_fence();
    Load::copy(src[32 + t], buffer[32 + t]);
    cp_async_fence();
    cp_async_wait<1>();
    __syncthreads();
    dst[t] = buffer[t ^ 1];
    cp_async_wait<0>();
    __syncthreads();
    dst[t + 32] = buffer[(t ^ 1) + 32];
}

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    int4 *src, *dst;
    check(cudaMallocManaged(&src, 64 * sizeof(int4)));
    check(cudaMallocManaged(&dst, 64 * sizeof(int4)));
    for (int i = 0; i < 64; ++i) src[i] = make_int4(i, i+1, i+2, i+3);
    exchange<<<1, 32>>>(src, dst);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 64; ++i) {
        int j = i ^ 1;
        assert(dst[i].x == j && dst[i].y == j+1 && dst[i].z == j+2 && dst[i].w == j+3);
    }
    check(cudaFree(src));
    check(cudaFree(dst));
}
