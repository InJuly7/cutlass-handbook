/* demo-meta
{
  "id": "cute.atom.copy_atom",
  "learned": false,
  "title": "Copy_Atom - 将复制操作与元素类型绑定",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Copy_Atom": "把一次复制操作和元素类型绑定"
  },
  "knowledge_points": [
    "标量原子复制一个 float; 显式 Traits 与直接传入操作类型都可构造原子."
  ],
  "prerequisites": [
    "cute.atom.universal_copy",
    "cutlass.numeric.aligned_array",
    "cute.atom.copy_traits",
    "cutlass.numeric.half_t",
    "cute.algorithm.copy",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    using Scalar = Copy_Atom<UniversalCopy<float>, float>;
    using Traits = Copy_Traits<UniversalCopy<float>>;
    using Explicit = Copy_Atom<Traits, float>;
    auto input = make_tensor<float>(make_shape(_1{}));
    auto output = make_tensor<float>(make_shape(_1{}));
    input(0) = float(threadIdx.x) + 0.5f;
    copy(Scalar{}, input, output);
    assert(output(0) == input(0));
    input(0) += 1.f;
    copy(Explicit{}, input, output);
    assert(output(0) == input(0));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
