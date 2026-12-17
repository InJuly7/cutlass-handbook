/* demo-meta
{
  "id": "cutlass.gemm.kernel_pingpong_fp8_fast_accum",
  "learned": false,
  "title": "KernelTmaWarpSpecializedPingpongFP8FastAccum · 选择 FP8 ping-pong 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedPingpongFP8FastAccum": "为 Hopper FP8 乘加选择 ping-pong 计算调度及 fast accumulation 路径."
  },
  "knowledge_points": [
    "核对构建器实际采用该调度. 两个 K tile、四个输出 tile 的 E4M3 GEMM 按行列逐项核对."
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_cooperative_fp8_fast_accum",
    "cutlass.gemm.kernel_pingpong"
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
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using F = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    float, float, H, Col, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Schedule = KernelTmaWarpSpecializedPingpongFP8FastAccum;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, F, Row, 16, F, Col, 16, float,
    TileShape, Cluster, Stages, Schedule>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Gemm = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }

int main() {
    static_assert(std::is_same_v<Main::DispatchPolicy::Schedule, Schedule>);
    constexpr int m = 256, n = 256, k = 256;
    cutlass::HostTensor<F, Row> a({m,k});
    cutlass::HostTensor<F, Col> b({k,n});
    cutlass::HostTensor<H, Col> c({m,n}), d({m,n});
    for (int i = 0; i < m*k; ++i) a.host_data()[i] = F(float(1 + (i / k) % 3));
    for (int i = 0; i < k*n; ++i) b.host_data()[i] = F(float(1 + (i / k) % 2));
    for (int i = 0; i < m*n; ++i) c.host_data()[i] = H(i % 3);
    a.sync_device();
    b.sync_device();
    c.sync_device();
    using cutlass::make_cute_packed_stride;
    auto sa = make_cute_packed_stride(Kernel::StrideA{}, make_shape(m,k,1));
    auto sb = make_cute_packed_stride(Kernel::StrideB{}, make_shape(n,k,1));
    auto sc = make_cute_packed_stride(Kernel::StrideC{}, make_shape(m,n,1));
    Gemm::Arguments args{GemmUniversalMode::kGemm, {m,n,k,1},
        {a.device_data(),sa,b.device_data(),sb},
        {{1.f,1.f},c.device_data(),sc,d.device_data(),sc}};
    Gemm op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    d.sync_host();
    for (int col = 0; col < n; ++col)
        for (int row = 0; row < m; ++row)
            assert(float(d.host_data()[col*m+row]) == k*(1+row%3)*(1+col%2) + (col*m+row)%3);
}
