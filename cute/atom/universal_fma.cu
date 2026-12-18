/* demo-meta
{
  "id": "cute.atom.universal_fma",
  "learned": false,
  "title": "UniversalFMA - 用标量乘加作为操作原子",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "UniversalFMA": "接受结果, 左输入, 右输入和累加值四种类型, 对每组标量计算 a * b + c."
  },
  "knowledge_points": [
    "传入 2, 3 和 5 得到 11, 累加输入保持为 5."
  ],
  "prerequisites": [
    "cute.atom.mma_atom",
    "cute.algorithm.gemm"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using Op = UniversalFMA<float, float, float, float>;
    auto a = make_tensor<float>(make_shape(_1{}));
    auto b = make_tensor<float>(make_shape(_1{}));
    auto c = make_tensor<float>(make_shape(_1{}));
    auto d = make_tensor<float>(make_shape(_1{}));
    a(0) = 2;
    b(0) = 3;
    c(0) = 5;
    gemm(MMA_Atom<Op>{}, d, a, b, c);
    assert(d(0) == 11 && c(0) == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
