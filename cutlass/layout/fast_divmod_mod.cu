/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_mod",
  "learned": false,
  "title": "FastDivmod::divmod - 返回商并写回余数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod::divmod": "以返回值传递商, 引用参数接收余数."
  },
  "knowledge_points": [
    "warp 中每个线程用固定除数 5 计算其编号的商与余数."
  ],
  "prerequisites": [
    "cutlass.layout.fast_divmod"
  ]
}
*/
#include <cassert>
#include <cutlass/fast_math.h>

using FastDivmod = cutlass::FastDivmod;

__global__ void probe(FastDivmod split) {
    int lane = threadIdx.x;
    int rem;
    int quotient = split.divmod(rem, lane);
    using Function = int (FastDivmod::*)(int&, int) const;
    static_assert(std::is_same_v<decltype(static_cast<Function>(&FastDivmod::divmod)), Function>);
    static_assert(std::is_same_v<decltype(quotient), int>);
    assert(quotient == lane / 5 && rem == lane % 5);
}

int main() {
    FastDivmod split(5);
    probe<<<1, 32>>>(split);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
