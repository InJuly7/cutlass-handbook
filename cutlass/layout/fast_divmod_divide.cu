/* demo-meta
{
  "id": "cutlass.layout.fast_divmod_divide",
  "learned": false,
  "title": "FastDivmod::divide - 用 divide 接口求商",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod::divide": "用 divide 接口求商"
  },
  "knowledge_points": [
    "固定除数 5, 14 的商为 2."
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
    static_assert(std::is_member_pointer_v<decltype(&FastDivmod::divide)>);
    assert(split.divide(14) == 2);
}

int main() {
    cutlass::FastDivmod split(5);
    probe<<<1, 32>>>(split);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
