/* demo-meta
{
  "id": "cute.arch.cp_async_wait",
  "learned": false,
  "title": "cp_async_wait - 指定允许剩余的组数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cp_async_wait": "等到本线程最多剩指定数量的最近提交组未完成"
  },
  "knowledge_points": [
    "先提交一个空组. wait<1> 允许剩一组, wait<0> 要求全部完成. 实际数据检查见组合实验."
  ],
  "prerequisites": [
    "cute.arch.cp_async_fence"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    cp_async_fence();
    cp_async_wait<1>();
    cp_async_wait<0>();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
