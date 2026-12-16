/* demo-meta
{
  "id": "cutlass.gemm.gemm_universal",
  "learned": false,
  "title": "GemmUniversal / can_implement / get_workspace_size / initialize / run · 检查参数和工作区",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "primitives": {
    "GemmUniversal": "通过模式参数选择设备端矩阵乘调用方式",
    "can_implement": "检查当前配置能否处理给定参数",
    "get_workspace_size": "查询额外存储字节数",
    "initialize": "绑定本次参数和工作区",
    "run": "启动已初始化的操作"
  },
  "knowledge_points": [
    "kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行",
    "can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_arguments"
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
