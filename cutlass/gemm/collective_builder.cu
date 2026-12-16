/* demo-meta
{
  "id": "cutlass.gemm.collective_builder",
  "learned": false,
  "title": "CollectiveBuilder / StageCountAutoCarveout / GemmUniversalAdapter · 从配置得到可调用类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "primitives": {
    "CollectiveBuilder": "根据类型、架构和分块配置选择主循环或尾处理类型",
    "StageCountAutoCarveout": "为其他共享存储预留容量后推导级数",
    "GemmUniversalAdapter": "将内核类型包装为设备调用接口"
  },
  "knowledge_points": [
    "CollectiveBuilder 先选 epilogue, StageCountAutoCarveout 扣除尾处理共享内存",
    "GemmUniversalAdapter 连接参数检查、工作区、初始化和 run",
    "make_cute_packed_stride 按 M-K-L、N-K-L 和 M-N-L 分别构建步长"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_universal",
    "cutlass.layout.make_cute_packed_stride",
    "cutlass.epilogue.sm90_evt"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cutlass/util/host_tensor.h>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
using H = cutlass::half_t;
using Col = cutlass::layout::ColumnMajor;
using Row = cutlass::layout::RowMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
constexpr int align_elems = 16 / sizeof(H);

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster,
    epi::EpilogueTileAuto, float, float, H, Col, align_elems,
    H, Col, align_elems, epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row, align_elems,
    H, Col, align_elems, float, TileShape, Cluster, Stages,
    collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Adapter = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }

int main() {
    constexpr int m = 128, n = 256, k = 64;
    cutlass::HostTensor<H, Row> a({m,k});
    cutlass::HostTensor<H, Col> b({k,n}), c({m,n}), d({m,n});
    for (int i = 0; i < m*k; ++i) a.host_data()[i] = H(1);
    for (int i = 0; i < k*n; ++i) b.host_data()[i] = H(2);
    for (int i = 0; i < m*n; ++i) c.host_data()[i] = H(3);
    a.sync_device();
    b.sync_device();
    c.sync_device();
    using cutlass::make_cute_packed_stride;
    auto sa = make_cute_packed_stride(Kernel::StrideA{}, make_shape(m,k,1));
    auto sb = make_cute_packed_stride(Kernel::StrideB{}, make_shape(n,k,1));
    auto sc = make_cute_packed_stride(Kernel::StrideC{}, make_shape(m,n,1));
    Adapter::Arguments args{GemmUniversalMode::kGemm, {m,n,k,1},
        {a.device_data(),sa,b.device_data(),sb},
        {{1.f,1.f},c.device_data(),sc,d.device_data(),sc}};
    Adapter op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Adapter::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    d.sync_host();
    for (int i = 0; i < m*n; ++i)
        assert(float(d.host_data()[i]) == 2*k+3);
}
