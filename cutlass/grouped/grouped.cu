/* demo-meta
{
  "id": "cutlass.grouped.grouped",
  "learned": false,
  "title": "一次启动两个不同尺寸的 GEMM",
  "standard": "c++17",
  "section": "cutlass/grouped",
  "kind": "cuda",
  "tags": [
    "TensorRT-LLM",
    "grouped"
  ],
  "knowledge_points": [
    "DefaultGemmGrouped 指定 SM80 TensorOp 和设备端调度",
    "sufficient 按组估算 CTA 数量, Arguments 绑定每组的设备指针和步长数组",
    "initialize 后调用 run, 分组检查结果"
  ],
  "prerequisites": [
    "cutlass.grouped.strides",
    "cutlass.gemm.basic"
  ],
  "references": [
    "https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L146-L172",
    "https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L187-L205",
    "https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L223-L247"
  ]
}
*/
#include <cassert>
#include <new>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/util/device_memory.h>

using namespace cutlass;
using namespace cutlass::gemm;
using H = half_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using End = epilogue::thread::LinearCombination<H, 8, float, float>;
using GroupKernel = kernel::DefaultGemmGrouped<
    H, Row, ComplexTransform::kNone, 8, H, Col, ComplexTransform::kNone, 8,
    H, Row, float, arch::OpClassTensorOp, arch::Sm80,
    GemmShape<128,128,32>, GemmShape<64,64,32>, GemmShape<16,8,16>,
    End, threadblock::GemmBatchedIdentityThreadblockSwizzle, 3,
    kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using Group = device::GemmGrouped<GroupKernel>;

void check(cudaError_t result) { assert(result == cudaSuccess); }
void check(Status result) { assert(result == Status::kSuccess); }

template<class T>
T* managed(int count) {
    T* ptr;
    check(cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

int main() {
    // 用统一内存简化上游的主机打包和设备拷贝. 两组的 K 和 N 都不同.
    constexpr int groups = 2;
    GemmCoord host[] = {{64,64,32}, {128,32,64}};
    auto shapes = managed<GemmCoord>(groups);
    auto a = managed<H*>(groups), b = managed<H*>(groups), d = managed<H*>(groups);
    auto ab = managed<int64_t>(groups), cd = managed<int64_t>(groups);
    for (int i = 0; i < groups; ++i) {
        new (shapes+i) GemmCoord(host[i]);
        int m = host[i].m(), n = host[i].n(), k = host[i].k();
        ab[i] = k;
        cd[i] = n;
        a[i] = managed<H>(m*k);
        b[i] = managed<H>(k*n);
        d[i] = managed<H>(m*n);
        for (int j = 0; j < m*k; ++j) a[i][j] = H(i+1);
        for (int j = 0; j < k*n; ++j) b[i][j] = H(1);
        for (int j = 0; j < m*n; ++j) d[i][j] = H(0);
    }
    int blocks = Group::sufficient(host, groups);
    assert(blocks > 0);
    Group::Arguments args(shapes, groups, blocks, End::Params(1.f, 0.f),
                          a, b, d, d, ab, ab, cd, cd, host);
    Group op;
    device_memory::allocation<uint8_t> workspace(op.get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < groups; ++i) {
        for (int j = 0; j < host[i].m()*host[i].n(); ++j)
            assert(float(d[i][j]) == (i+1)*host[i].k());
        check(cudaFree(a[i]));
        check(cudaFree(b[i]));
        check(cudaFree(d[i]));
    }
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(d));
    check(cudaFree(ab));
    check(cudaFree(cd));
    check(cudaFree(shapes));
}
