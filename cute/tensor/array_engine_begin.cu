/* demo-meta
{
  "id": "cute.tensor.array_engine_begin",
  "learned": false,
  "title": "ArrayEngine::begin - 取得自有存储的首地址",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ArrayEngine::begin": "返回 ArrayEngine 的元素迭代器, 可用于读写其存储."
  },
  "knowledge_points": [
    "一个 warp 共用 ArrayEngine 的 32 项共享内存; 各 lane 经 begin 返回的地址写数据, 同步后读取相邻 lane 写入的值."
  ],
  "prerequisites": [
    "cute.tensor.array_engine"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    __shared__ ArrayEngine<int, 32> storage;
    auto ptr = storage.begin();
    int lane = threadIdx.x;
    ptr[lane] = lane + 7;
    __syncwarp();
    assert(storage.begin()[lane ^ 1] == (lane ^ 1) + 7);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
