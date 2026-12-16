/* demo-meta
{
  "id": "cute.algorithm.async_copy",
  "learned": false,
  "title": "SM80 提交两组复制, 先消费第一组",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "tags": [
    "lei",
    "async_copy"
  ],
  "knowledge_points": [
    "SM80_CP_ASYNC_CACHEALWAYS 从全局内存异步搬到共享内存, cp_async_fence 按线程提交一组",
    "cp_async_wait<1> 允许最近一组未完成, cp_async_wait<0> 排空. 读取相邻线程的数据前还要块同步"
  ],
  "prerequisites": [
    "cute.algorithm.vector_mask"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L278-L281",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1391-L1391",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1435-L1436"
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
