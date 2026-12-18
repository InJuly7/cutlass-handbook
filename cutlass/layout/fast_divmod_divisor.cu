/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_divisor",
  "learned": false,
  "title": "FastDivmod::divisor - 读取预计算使用的除数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod::divisor": "读取预计算使用的除数"
  },
  "knowledge_points": [
    "构造除数为 5 的对象后, divisor 保存 5."
  ],
  "prerequisites": [
    "cutlass.layout.fast_divmod"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/fast_math.h>
using FastDivmod = cutlass::FastDivmod;
__global__ void probe(cutlass::FastDivmod split) {
    static_assert(std::is_member_pointer_v<decltype(&FastDivmod::divisor)>);
    assert(split.divisor == 5);
}

int main() {
    cutlass::FastDivmod split(5);
    probe<<<1, 32>>>(split);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
