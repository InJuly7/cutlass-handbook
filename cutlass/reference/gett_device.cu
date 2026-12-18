/* demo-meta
{
  "id": "cutlass.reference.gett_device",
  "learned": false,
  "title": "cutlass::reference::device::gett · 在 GPU 上生成通用张量乘加参考值",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::device::gett": "依据 MNKL 和四种逐轴步长计算 alpha × A × B + beta × C，并写入 D。"
  },
  "knowledge_points": [
    "在两批 2×2×2 乘加中使用非零 beta，逐个输出与独立标量循环比较。"
  ],
  "prerequisites": [
    "cutlass.reference.gemm3x",
    "cute.layout.make_stride"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/reference/device/gett.hpp>

int main() {
    using namespace cute;
    float* a;
    float* b;
    float* c;
    float* d;
    assert(cudaMallocManaged(&a, 8 * sizeof(float)) == cudaSuccess);
    assert(cudaMallocManaged(&b, 8 * sizeof(float)) == cudaSuccess);
    assert(cudaMallocManaged(&c, 8 * sizeof(float)) == cudaSuccess);
    assert(cudaMallocManaged(&d, 8 * sizeof(float)) == cudaSuccess);
    for (int i = 0; i < 8; ++i) {
        a[i] = i + 1;
        b[i] = 2 * i - 3;
        c[i] = i - 2;
        d[i] = 0;
    }
    const auto shape = make_shape(_2{}, _2{}, _2{}, _2{});
    const auto stride = make_stride(_1{}, _2{}, _4{});
    cutlass::reference::device::gett(shape, a, stride, b, stride, 0.f,
                                    c, stride, d, stride, 2.f, 3.f);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int l = 0; l < 2; ++l)
        for (int n = 0; n < 2; ++n)
            for (int m = 0; m < 2; ++m) {
                const int base = 4 * l;
                const int out = base + m + 2*n;
                const float sum = a[base+m]*b[base+n] + a[base+m+2]*b[base+n+2];
                assert(d[out] == 2*sum + 3*c[out]);
            }
    assert(cudaFree(a) == cudaSuccess);
    assert(cudaFree(b) == cudaSuccess);
    assert(cudaFree(c) == cudaSuccess);
    assert(cudaFree(d) == cudaSuccess);
}
