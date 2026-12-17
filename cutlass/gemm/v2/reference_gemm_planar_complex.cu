/* demo-meta
{
  "id": "cutlass.gemm.v2.reference_gemm_planar_complex",
  "learned": false,
  "title": "GemmPlanarComplex · 执行实部和虚部分开存放的复数 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmPlanarComplex": "执行实部和虚部分开存放的复数 GEMM"
  },
  "knowledge_points": [
    "用 CUTLASS 设备参考实现计算 1×1 复数乘法，并在主机逐个核对两个输出平面。"
  ],
  "prerequisites": [
    "cutlass.gemm.complex_transform",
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
#include <cutlass/util/reference/device/gemm_planar_complex.h>

int main() {
    using C = cutlass::complex<float>;
    using L = cutlass::layout::RowMajor;
    using Ref = cutlass::TensorRefPlanarComplex<float,L>;
    float* data;
    auto code=cudaMallocManaged(&data,8*sizeof(float));
    assert(code==cudaSuccess);
    data[0]=1.f; data[1]=2.f; data[2]=3.f; data[3]=1.f;
    data[4]=0.f; data[5]=0.f; data[6]=0.f; data[7]=0.f;
    cutlass::reference::device::GemmPlanarComplex({1,1,1},C(1.f),
        Ref{data,L(1),1},cutlass::ComplexTransform::kNone,
        Ref{data+2,L(1),1},cutlass::ComplexTransform::kNone,C(0.f),
        Ref{data+4,L(1),1},Ref{data+6,L(1),1},C(0.f));
    code=cudaDeviceSynchronize();
    assert(code==cudaSuccess);
    assert(data[6]==1.f && data[7]==7.f);
    code=cudaFree(data); assert(code==cudaSuccess);
}
