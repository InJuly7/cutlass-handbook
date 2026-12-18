/* demo-meta
{
  "id": "cute.arch.tma_store_arrive",
  "learned": false,
  "title": "tma_store_arrive - 提交异步写出组",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_store_arrive": "提交本线程发起的 TMA 写出组"
  },
  "knowledge_points": [
    "本例提交一个空组, 不读取共享内存. 有数据的写出见组合实验."
  ],
  "prerequisites": [
    "cute.arch.sm90_tma_store"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

__global__ void probe() {
    tma_store_arrive();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
