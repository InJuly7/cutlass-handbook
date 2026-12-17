/* demo-meta
{
  "id": "cutlass.gemm.run",
  "learned": false,
  "title": "run · 提交已经初始化的操作",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "run": "启动已初始化的操作"
  },
  "knowledge_points": [
    "同步后检查 8 个输出. beta 为 -1, 因此每个输出都减去原值 5."
  ],
  "prerequisites": [
    "cutlass.gemm.initialize"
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
    auto ready = op.initialize(args);
    assert(ready == cutlass::Status::kSuccess);
    auto status = op.run();
    assert(status == cutlass::Status::kSuccess);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < m*n; ++i)
        assert(c[i] == 2*k*(i/m+1) - 5);
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
}
