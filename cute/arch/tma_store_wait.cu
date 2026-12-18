/* demo-meta
{
  "id": "cute.arch.tma_store_wait",
  "learned": false,
  "title": "tma_store_wait - 等待写出组读取完毕",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_store_wait": "等待指定数量以外的写出组完成共享内存读取"
  },
  "knowledge_points": [
    "参数 0 要求没有待读取的组. 这里用空组验证调用, 不以此判断全局写回对主机可见."
  ],
  "prerequisites": [
    "cute.arch.tma_store_arrive"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

__global__ void probe() {
    tma_store_arrive();
    tma_store_wait<0>();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
