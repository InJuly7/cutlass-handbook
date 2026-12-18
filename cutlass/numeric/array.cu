/* demo-meta
{
  "id": "cutlass.numeric.array",
  "learned": false,
  "title": "Array - 固定长度数组",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Array": "固定长度的同类型元素容器"
  },
  "knowledge_points": [
    "下标范围从 0 到 3. 最后一个元素的值为 9."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/array.h>

using namespace cute;

__global__ void probe() {
    cutlass::Array<int, 4> a;
    for (int i = 0; i < 4; ++i) a[i] = i * i;
    assert(a[3] == 9);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
