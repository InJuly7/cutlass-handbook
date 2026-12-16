/* demo-meta
{
  "id": "cute.arch.cp_async_fence",
  "learned": false,
  "title": "cp_async_fence · 提交当前组",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cp_async_fence": "提交本线程之前尚未分组的复制"
  },
  "knowledge_points": [
    "没有待提交的复制时形成空组. 这里每个线程独立提交一个空组, 不读共享内存."
  ],
  "prerequisites": [
    "cute.arch.cp_async_load"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    cp_async_fence();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
