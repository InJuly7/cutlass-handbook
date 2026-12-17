/* demo-meta
{
  "id": "cutlass.gemm.adapter_grouped_call",
  "learned": false,
  "title": "组合 · 用指针数组一次运行两个不同形状的 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "模拟两个专家收到不同 token 数. 为每组传独立的 MNK、A/B/C/D 指针和 stride.",
    "同一次算子启动后逐组核对输出, 确认结果写入对应的缓冲区."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_call",
    "cutlass.gemm.group_problem_shape",
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.ptr_array_tma_warp_specialized_cooperative",
    "cutlass.epilogue.fusion_linear_combination",
    "cutlass.runtime.kernel_info",
    "cutlass.gemm.internal_stride_a",
    "cutlass.gemm.internal_stride_b",
    "cutlass.gemm.internal_stride_c",
    "cutlass.gemm.internal_stride_d",
    "cutlass.runtime.make_kernel_hardware_info"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/host_tensor.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
namespace fusion = cutlass::epilogue::fusion;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;


using Problem = GroupProblemShape<Shape<int,int,int>>;
using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    float, float, H, Col*, 8, H, Col*, 8, cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative,
    fusion::LinearCombination<H,float>>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row*, 8, H, Col*, 8, float,
    TileShape, Cluster, Stages, KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Problem, Main, End>;
using Gemm = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }
void check(cudaError_t s) { assert(s == cudaSuccess); }

template<class T>
T* managed(int count) {
    T* result;
    check(cudaMallocManaged(&result, count * sizeof(T)));
    return result;
}

int main() {
    constexpr int groups = 2;
    auto* problem = managed<Shape<int,int,int>>(groups);
    auto** a = managed<H const*>(groups);
    auto** b = managed<H const*>(groups);
    auto** c = managed<H const*>(groups);
    auto** d = managed<H*>(groups);
    auto* sa = managed<Kernel::InternalStrideA>(groups);
    auto* sb = managed<Kernel::InternalStrideB>(groups);
    auto* sc = managed<Kernel::InternalStrideC>(groups);
    auto* sd = managed<Kernel::InternalStrideD>(groups);
    for (int g = 0; g < groups; ++g) {
        int m = 64 * (g + 1), n = 128, k = 64;
        problem[g] = make_shape(m,n,k);
        H* a_data = managed<H>(m*k);
        H* b_data = managed<H>(n*k);
        H* c_data = managed<H>(m*n);
        d[g] = managed<H>(m*n);
        for (int i = 0; i < m*k; ++i) a_data[i] = H(g + 1);
        for (int i = 0; i < n*k; ++i) b_data[i] = H(2);
        for (int i = 0; i < m*n; ++i) c_data[i] = H(i % 3);
        a[g] = a_data;
        b[g] = b_data;
        c[g] = c_data;
        using cutlass::make_cute_packed_stride;
        sa[g] = make_cute_packed_stride(Kernel::InternalStrideA{}, make_shape(m,k,1));
        sb[g] = make_cute_packed_stride(Kernel::InternalStrideB{}, make_shape(n,k,1));
        sc[g] = make_cute_packed_stride(Kernel::InternalStrideC{}, make_shape(m,n,1));
        sd[g] = make_cute_packed_stride(Kernel::InternalStrideD{}, make_shape(m,n,1));
    }
    auto hw = cutlass::KernelHardwareInfo::make_kernel_hardware_info<Kernel>(0);
    Gemm::Arguments args{GemmUniversalMode::kGrouped,
        {groups, problem, problem}, {a,sa,b,sb}, {{},c,sc,d,sd}, hw};
    args.epilogue.thread.alpha = 1.f;
    args.epilogue.thread.beta = 1.f;
    Gemm op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    check(cudaDeviceSynchronize());

    for (int g = 0; g < groups; ++g) {
        auto [m,n,k] = problem[g];
        for (int i = 0; i < m*n; ++i)
            assert(float(d[g][i]) == 2*k*(g+1) + i%3);
        check(cudaFree(const_cast<H*>(a[g])));
        check(cudaFree(const_cast<H*>(b[g])));
        check(cudaFree(const_cast<H*>(c[g])));
        check(cudaFree(d[g]));
    }
    check(cudaFree(sd));
    check(cudaFree(sc));
    check(cudaFree(sb));
    check(cudaFree(sa));
    check(cudaFree(d));
    check(cudaFree(c));
    check(cudaFree(b));
    check(cudaFree(a));
    check(cudaFree(problem));
}
