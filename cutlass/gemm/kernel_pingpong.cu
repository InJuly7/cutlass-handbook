/* demo-meta
{
  "id": "cutlass.gemm.kernel_pingpong",
  "learned": false,
  "title": "KernelTmaWarpSpecializedPingpong · 选择交替推进输出 tile 的主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedPingpong": "作为 Hopper CollectiveBuilder 的主循环调度标签, 让 kernel 采用 ping-pong 计算角色."
  },
  "knowledge_points": [
    "指定标签后核对构建器实际采用的 Schedule. 运行覆盖四个输出 tile 的 GEMM 并逐项核对."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_call",
    "cutlass.gemm.allocation",
    "cutlass.gemm.epi_tma"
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
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    float, float, H, Col, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Schedule = KernelTmaWarpSpecializedPingpong;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Col, 8, float,
    TileShape, Cluster, Stages, Schedule>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Gemm = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }

int main() {
    static_assert(std::is_same_v<Main::DispatchPolicy::Schedule, Schedule>);
    constexpr int m = 256, n = 256, k = 128;
    cutlass::HostTensor<H, Row> a({m,k});
    cutlass::HostTensor<H, Col> b({k,n}), c({m,n}), d({m,n});
    for (int i = 0; i < m*k; ++i) a.host_data()[i] = H(1);
    for (int i = 0; i < k*n; ++i) b.host_data()[i] = H(2);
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
    for (int i = 0; i < m*n; ++i) assert(float(d.host_data()[i]) == 2*k + i % 3);
}
