/* demo-meta
{
  "id": "cute.util.thread",
  "learned": false,
  "title": "thread - 筛选指定 block 中的 lane",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "thread": "判断当前 CUDA 线程的线性编号与 block 编号是否等于指定值."
  },
  "knowledge_points": [
    "在每个 32 线程块里仅 block 0 的 lane 7 满足 thread(7,0)."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/util/debug.hpp>

using namespace cute;

__global__ void probe() {
    assert(cute::thread(7, 0) == (threadIdx.x == 7));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
