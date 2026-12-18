/* demo-meta
{
  "id": "cute.tma.bulk_copy_s2g",
  "learned": false,
  "title": "SM90_BULK_COPY_S2G - 把共享内存的一段连续字节写回全局内存",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_BULK_COPY_S2G": "从共享地址, 全局地址和大小发出 bulk copy, 由 bulk group 管理完成."
  },
  "knowledge_points": [
    "每个 lane 填一个共享值. 单 lane 发布写入并提交传输组, 主机检查全部 32 个元素."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.tma.tma_store_fence",
    "cute.arch.tma_store_arrive",
    "cute.arch.tma_store_wait"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void write_out(int* output) {
    alignas(16) __shared__ int shared[32];
    shared[threadIdx.x] = 5 * int(threadIdx.x) + 2;
    cute::tma_store_fence();
    __syncwarp();
    if (threadIdx.x == 0) {
        cute::SM90_BULK_COPY_S2G::copy(shared, output, sizeof(shared));
        cute::tma_store_arrive();
        cute::tma_store_wait<0>();
    }
}

int main() {
    int* output;
    auto result = cudaMallocManaged(&output, 32 * sizeof(int));
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) output[i] = -1;
    write_out<<<1, 32>>>(output);
    result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == 5 * i + 2);
    result = cudaFree(output);
    assert(result == cudaSuccess);
}
