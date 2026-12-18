/* demo-meta
{
  "id": "cute.layout.basis_value",
  "learned": false,
  "title": "basis_value - 取坐标基向量的系数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "basis_value": "对 ScaledBasis 返回其标量系数, 对普通标量返回自身."
  },
  "knowledge_points": [
    "第 1 轴上系数为 7 的基向量取出 7; 普通整数 5 保持为 5."
  ],
  "prerequisites": [
    "cute.layout.scaled_basis"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto basis = ScaledBasis<int, 1>{7};
    assert(basis_value(basis) == 7);
    assert(basis_value(5) == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
