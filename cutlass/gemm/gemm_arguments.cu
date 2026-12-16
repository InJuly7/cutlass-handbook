/* demo-meta
{
  "id": "cutlass.gemm.gemm_arguments",
  "learned": false,
  "title": "Gemm::Arguments · 绑定指针与主维步长",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "primitives": {
    "Gemm::Arguments": "将问题形状、矩阵引用和缩放因子打包为一次调用的参数"
  },
  "knowledge_points": [
    "Gemm::Arguments 中 TensorRef 的 leading dimension 以元素计, 列主序 A 取 M, B 取 K",
    "C 与 D 复用存储, 非零 beta 保留旧值贡献"
  ],
  "prerequisites": [
    "cutlass.layout.packed",
    "cute.algorithm.gemm"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    constexpr int m = 2, n = 4, k = 3;
    float *a, *b, *c;
    check(cudaMallocManaged(&a, m*k*sizeof(float)));
    check(cudaMallocManaged(&b, k*n*sizeof(float)));
    check(cudaMallocManaged(&c, m*n*sizeof(float)));
    for (int i = 0; i < m*k; ++i) a[i] = 1;
    for (int i = 0; i < k*n; ++i) b[i] = i / k + 1;
    for (int i = 0; i < m*n; ++i) c[i] = 5;
    Gemm::Arguments args({m,n,k}, {a,m}, {b,k}, {c,m}, {c,m}, {2.f,-1.f});
    Gemm op;
    auto status = op(args);
    assert(status == cutlass::Status::kSuccess);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < m*n; ++i)
        assert(c[i] == 2*k*(i/m+1) - 5);
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
}
