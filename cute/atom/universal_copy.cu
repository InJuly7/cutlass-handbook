/* demo-meta
{
  "id": "cute.atom.universal_copy",
  "learned": false,
  "title": "UniversalCopy · 指定一次赋值的访问类型",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "UniversalCopy": "用指定访问类型做一次普通赋值"
  },
  "knowledge_points": [
    "把一个 int 从 src 复制到 dst, 源值不变."
  ],
  "prerequisites": [
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int src = 17, dst = 0;
    UniversalCopy<int>::copy(src, dst);
    assert(src == 17 && dst == 17);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
