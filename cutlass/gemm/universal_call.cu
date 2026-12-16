/* demo-meta
{
  "id": "cutlass.gemm.universal_call",
  "learned": false,
  "title": "组合 · 验证矩阵跨度与行步长",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行",
    "can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_universal"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/util/device_memory.h>

using Row = cutlass::layout::RowMajor;
using Gemm = cutlass::gemm::device::GemmUniversal<float, Row, float, Row, float, Row>;

void check(cudaError_t status) { assert(status == cudaSuccess); }
void check(cutlass::Status status) { assert(status == cutlass::Status::kSuccess); }

int main() {
    constexpr int m = 2, n = 4, k = 3;
    float *a, *b, *c, *d;
    check(cudaMallocManaged(&a, m*k*sizeof(float)));
    check(cudaMallocManaged(&b, k*n*sizeof(float)));
    check(cudaMallocManaged(&c, m*n*sizeof(float)));
    check(cudaMallocManaged(&d, m*n*sizeof(float)));
    for (int i = 0; i < m*k; ++i) a[i] = 1 + i/k;
    for (int i = 0; i < k*n; ++i) b[i] = 1 + i%n;
    for (int i = 0; i < m*n; ++i) c[i] = 2;
    Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
                         {m,n,k}, 1, {1.f, -1.f}, a, b, c, d,
                         m*k, n*k, m*n, m*n, k, n, n, n);
    Gemm op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < m*n; ++i) {
        assert(c[i] == 2);
        assert(d[i] == k * (1 + i/n) * (1 + i%n) - 2);
    }
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
    check(cudaFree(d));
}
