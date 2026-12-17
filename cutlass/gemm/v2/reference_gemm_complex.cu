/* demo-meta
{
  "id": "cutlass.gemm.v2.reference_gemm_complex",
  "learned": false,
  "title": "GemmComplex · 用复数 GEMM 参考实现校验实部和虚部",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmComplex": "用复数 GEMM 参考实现校验实部和虚部"
  },
  "knowledge_points": [
    "用 1×1 矩阵验证共轭乘法，确认 (1−2i)(3+i) 的实部为 5，虚部为 −5。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
    "cutlass.layout.tensor_ref",
    "cutlass.numeric.complex_number"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gemm_complex.h>

int main() {
    using C = cutlass::complex<float>;
    using L = cutlass::layout::RowMajor;
    C a{1.f,2.f},b{3.f,1.f},c{},d{};
    cutlass::reference::host::GemmComplex({1,1,1},C(1.f),
        cutlass::TensorRef<C,L>{&a,L(1)},cutlass::ComplexTransform::kConjugate,
        cutlass::TensorRef<C,L>{&b,L(1)},cutlass::ComplexTransform::kNone,C(0.f),
        cutlass::TensorRef<C,L>{&c,L(1)},cutlass::TensorRef<C,L>{&d,L(1)},C(0.f));
    assert(d.real()==5.f && d.imag()==-5.f);
}
