/* demo-meta
{
  "id": "cutlass.epilogue.atomic_add",
  "learned": false,
  "title": "atomic_add · 将多个线程的值累加到同一地址",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "atomic_add": "以原子方式把输入加到目标指针所指的值上."
  },
  "knowledge_points": [
    "一个 warp 每线程加 1, 同步后总和为 32."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/functional.h>

using namespace cute;

__global__ void probe() {
    __shared__ float result;
    if (threadIdx.x == 0) result = 0;
    __syncthreads();
    cutlass::atomic_add<float> op;
    op(&result, 1.f);
    __syncthreads();
    assert(result == 32.f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
